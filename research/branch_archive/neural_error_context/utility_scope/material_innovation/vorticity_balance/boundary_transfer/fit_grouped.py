"""Cross-fitted signed residuals with an observed local change scale."""
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F

from acquire_poitiers import sha_file, write
from audit_boundary import measured_cache, ROOT
from audit_deformation import derivative
from calibrated_centers import calibrated_panels
from deformation_data import ROOT as ARCHIVE
from fit_coverage import records
from prepare_coverage import fingerprints
from ridge_data import SCALE
from run_innovations import read_json
from score_external import GZIP
from train_prefix import configure

OUT = ROOT / "grouped_fit"
FOLDS = (("1781", "4406"), ("3562", "9000"), ("6281", "8062"))
ARMS = ("global_native", "global_history", "local_native", "local_history")
STEPS = (320, 640)
SEED = 42
NUMERIC_ROLES = ("sim_fit", "sim_validation", "new_forcing")
# This pilot checkpoint was written before the score-only time field was bound.
PRE_SCORE_TIME_FIX = "36a993ad4fb5b513f69039f0e00eac01e436187bce5fd5e09190d518c446fb91"


class Readout(nn.Module):
    def __init__(self):
        super().__init__()
        self.obs = nn.Conv2d(42, 12, 3, padding=1)
        self.ask = nn.Conv3d(18, 16, 3, padding=1)
        self.fuse = nn.Conv3d(28, 16, 3, padding=1)
        self.decode = nn.Conv3d(16, 16, (1, 3, 3), padding=(0, 1, 1))
        self.out = nn.Conv3d(16, 2, 1)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, observed, base, native, rate, arm):
        last = observed[:, :, -1:]
        visible = torch.where(rate[:, None, None, None, None] == 1, observed[:, :, 1::2], observed[:, :, -10:])
        local_change = visible.diff(dim=2).square().mean(2)
        local_scale = (F.avg_pool2d(local_change, 4) + .005 ** 2).sqrt()
        context = (local_scale / SCALE).log()
        scale = local_scale.unsqueeze(2) if arm.startswith("local") else SCALE
        history = F.avg_pool3d(observed - last, (1, 4, 4)) / scale
        attention = self.obs(torch.cat((history.flatten(1, 2).asinh(), context), 1))
        context = context.unsqueeze(2).expand(-1, -1, 20, -1, -1)
        lead = (torch.arange(1, 21, device=base.device, dtype=base.dtype) / 20)[None, None, :, None, None]
        lead = lead.expand_as(context[:, :1])
        clocks = rate.to(base)[:, None, None, None, None].expand_as(lead)
        alternative = native if arm.endswith("_native") else last
        gap = alternative - base
        inclusive = torch.diff(base, dim=2, prepend=last)
        features = (base - last, gap, derivative(gap, 2), inclusive,
                    derivative(base, 3), derivative(base, 4), derivative(base, 2))
        query = F.avg_pool3d(torch.cat(features, 1), (1, 4, 4))
        # Preserve both velocity units in their corresponding channels.
        if torch.is_tensor(scale):
            scale = scale.repeat(1, len(features), 1, 1, 1)
        q = self.ask(torch.cat(((query / scale).asinh(), context, lead, clocks), 1))
        z = self.fuse(torch.cat((F.silu(q), F.silu(attention).unsqueeze(2).expand(-1, -1, 20, -1, -1)), 1))
        output = self.out(F.silu(self.decode(F.silu(z))))
        return F.interpolate(output, size=(20, 32, 64), mode="trilinear", align_corners=True) * SCALE, z


def panel(x, y, rows, h, refs):
    assert x.shape == y.shape == h.shape and x.shape[1:] == (2, 20, 32, 64)
    return dict(x=x, y=y, h=h, rows=rows, refs=refs,
                rate=torch.tensor([r["rate"] for r in rows], dtype=torch.long))


def data():
    all_ = {}
    for role, numeric in calibrated_panels().items():
        refs = numeric["refs"]
        controls = {k: refs[k] for k in ("native", "simple_refit", "strong_direct", "ordinary_logit",
                                          "ordinary_ridge", "empirical", "linear", "fforma6")}
        controls["motion_point"] = numeric["calibrated"][0]
        controls["frozen_history"] = refs["fixed_H"]
        all_[role] = panel(numeric["x"], numeric["y"], numeric["rows"], refs["fixed_H"], controls)
    x, y, observed = measured_cache()
    refs = observed["refs"]
    refs["frozen_history"] = refs["history_point"]
    all_["measured"] = panel(x, y, observed["rows"], refs["frozen_history"], refs)
    for role in all_:
        all_[role]["refs"]["persistence"] = all_[role]["x"][:, :, -1:].expand_as(all_[role]["x"])
        all_[role]["refs"]["past_mean"] = all_[role]["x"].mean(dim=2, keepdim=True).expand_as(all_[role]["x"])
    return all_


def verify(all_):
    hashes = {}
    for role, p in all_.items():
        assert len(p["rows"]) == len(p["x"])
        meta = pd.DataFrame(p["rows"])
        assert not meta.duplicated(["file", "boundary", "rate"]).any()
        for _, rows in meta.groupby(["file", "boundary"]):
            a, b = rows.sort_values("rate").index
            assert torch.equal(p["x"][a, :, 1::2], p["x"][b, :, -10:])
            assert torch.equal(p["y"][a, :, 1::2], p["y"][b, :, :10])
        hashes[role] = fingerprints(p["rows"], p["x"], p["y"])
    for index, left in enumerate(all_):
        for right in tuple(all_)[index + 1:]:
            combined_left = set.union(*hashes[left].values())
            combined_right = set.union(*hashes[right].values())
            assert combined_left.isdisjoint(combined_right), (left, right)
    groups = {r["file"]: str(r["group"]) for r in all_["measured"]["rows"]}
    for index, left in enumerate(sorted(groups)):
        for right in sorted(groups)[index + 1:]:
            if groups[left] != groups[right]:
                assert hashes["measured"]["real_controlled_cylinder", left].isdisjoint(
                    hashes["measured"]["real_controlled_cylinder", right]), (left, right)
    return [{"role": role, "files": len(sets), "frames": len(set.union(*sets.values()))} for role, sets in hashes.items()]


def pairs(meta, groups=None):
    by_file = {}
    allowed = meta if groups is None else meta[~meta.group.astype(str).isin(groups)]
    for name, part in allowed.groupby("file"):
        by_file[name] = [group.sort_values("rate").index.tolist() for _, group in part.groupby("boundary")]
        assert all(tuple(meta.loc[i, "rate"]) == (1, 2) for i in by_file[name])
    return by_file


def schedule(numeric, measured, fold):
    rng = np.random.default_rng(SEED + fold)
    libraries = (pairs(numeric), pairs(measured, FOLDS[fold]))
    order = []
    for _ in range(STEPS[-1]):
        partitions = []
        for bank in libraries:
            files = rng.choice(sorted(bank), size=2, replace=False)
            partitions.append([i for f in files for i in bank[f][rng.integers(len(bank[f]))]])
        order.append(partitions)
    return order


def inputs(pack, indices, arm):
    x, h, r = (pack[k][indices].cuda() for k in ("x", "h", "rate"))
    b = pack["refs"]["native"][indices].cuda() if arm.endswith("_native") else None
    return x, h, b, r


def training_batch(packs, sections, arm):
    parts = [inputs(p, s, arm) for p, s in zip(packs, sections)]
    args = tuple(torch.cat(z) if z[0] is not None else None for z in zip(*parts))
    target = torch.cat([p["y"][s] for p, s in zip(packs, sections)]).cuda()
    return args, target


def train(packs, order, arm, path, definition):
    path.mkdir(parents=True, exist_ok=True)
    receipt = path / "receipt.json"
    if receipt.exists():
        old = read_json(receipt)
        assert old["definition"] == definition and read_json(path / "order.json") == order
        assert all(sha_file(path / f) == h for f, h in old["products"].items())
        return 0
    torch.manual_seed(SEED)
    head = Readout().cuda()
    optimizer = torch.optim.AdamW(head.parameters(), lr=.0008, weight_decay=.0001)
    logs = []
    for step, sections in enumerate(order, 1):
        args, truth = training_batch(packs, sections, arm)
        d, hidden = head(*args, arm)
        if step == 1:
            assert d.count_nonzero() == 0
        residual = (args[1] + d - truth) / SCALE
        errors = residual.square()
        optimizer.zero_grad(set_to_none=True)
        errors.mean().backward()
        g = nn.utils.clip_grad_norm_(head.parameters(), 1.)
        if step == 2:
            assert head.obs.weight.grad.norm().item() > 0 and head.ask.weight.grad.norm().item() > 0
        optimizer.step()
        logs.append([step, *torch.stack((errors.mean(), errors[:, :, :1].mean(), errors[:, :, :5].mean(),
            errors[:, :, -5:].mean(), errors[:4].mean(), errors[4:].mean(), d.square().mean(), hidden.var(), g,
            head.ask.weight.grad.norm())).detach().cpu().tolist()])
        if step in STEPS:
            torch.save(head.state_dict(), path / f"step{step}.pt")
    assert np.isfinite(logs).all()
    columns = ["step", "mse", "first", "early5", "late5", "numeric", "measured", "delta_energy",
               "feature_var", "grad_norm", "query_grad_norm"]
    pd.DataFrame(logs, columns=columns).to_csv(path / "train.csv", index=False)
    write(path / "order.json", order)
    write(receipt, dict(definition=definition, updates=len(order), parameters=sum(m.numel() for m in head.parameters()),
          products={f.name: sha_file(f) for f in path.iterdir() if f != receipt}))
    return len(order)


def restore(path, step):
    w = path / f"step{step}.pt"
    assert sha_file(w) == read_json(path / "receipt.json")["products"][w.name]
    model = Readout().cuda().eval().requires_grad_(False)
    model.load_state_dict(torch.load(w, map_location="cuda", weights_only=True))
    return model


@torch.inference_mode()
def forecast(pack, indices, arm, model):
    output = []
    for j in range(0, len(indices), 8):
        args = inputs(pack, indices[j:j + 8], arm)
        output.append((args[1] + model(*args, arm)[0]).cpu())
    return torch.cat(output)


def physical(pack, indices, forecast_, role, arm, step, fold):
    rows = [dict(pack["rows"][i], case=str(pack["rows"][i]["group"]),
                 actual_dt_s=pack["rows"][i]["dt"], source_equivalent_dt_s=pack["rows"][i]["dt"]) for i in indices]
    y = pack["y"][indices]
    target = SimpleNamespace(rows=rows, target=y, mask=torch.ones_like(y[:, 0], dtype=torch.bool))
    return [dict(r, role=role, fold=fold) for r in records(target, forecast_, "grouped", arm, step, SEED)]


def main():
    configure()
    torch.set_num_threads(4)
    all_ = data()
    check = verify(all_)
    OUT.mkdir(exist_ok=True)
    identity = OUT / "definition.json"
    spec = dict(code=sha_file(__file__), protocol=sha_file(ROOT / "READOUT.md"),
                calculated=sha_file(ARCHIVE / "calibrated_centers.json"),
                measured=sha_file(ARCHIVE / "measured_transfer/receipt.json"), folds=[list(f) for f in FOLDS],
                seed=SEED, source_frames=check, steps=list(STEPS), arms=list(ARMS))
    if identity.exists():
        saved = read_json(identity)
        assert saved == spec or saved == dict(spec, code=PRE_SCORE_TIME_FIX)
    else:
        write(identity, spec)
    definition = sha_file(identity)
    q = []
    updates = 0
    fits = {}
    p = all_["sim_fit"], all_["measured"]
    n, m = (pd.DataFrame(g["rows"]) for g in p)
    for i, groups in enumerate(FOLDS):
        order = schedule(n, m, i)
        assert all(str(m.loc[j, "group"]) not in groups for _, index in order for j in index)
        roles = {r: list(range(len(all_[r]["rows"]))) for r in NUMERIC_ROLES if r != "sim_fit"}
        roles["measured"] = m[m.group.astype(str).isin(groups)].index.tolist()
        assert len(roles["measured"]) > 0
        for arm in ARMS:
            key = f"{i}/{arm}"
            path = OUT / key
            updates += train(p, order, arm, path, definition)
            fits[key] = sha_file(path / "receipt.json")
            for step in STEPS:
                head = restore(path, step)
                for role, ids in roles.items():
                    pack = all_[role]
                    q.extend(physical(pack, ids, forecast(pack, ids, arm, head), role, arm, step, i))
            print(i, arm, "fit and scored", flush=True)
        for role, ids in roles.items():
            if role != "measured" and i:
                continue
            pack = all_[role]
            for arm, prediction in pack["refs"].items():
                q.extend(physical(pack, ids, prediction[ids], role, arm, 0, i if role == "measured" else -1))
    results = pd.DataFrame(q)
    keys = ["role", "file", "boundary", "rate", "fold", "checkpoint", "arm"]
    assert not results.duplicated(keys + ["lead"]).any()
    assert results.groupby(keys).lead.nunique().eq(20).all()
    results = results.assign(first=results.mse.where(results.lead.eq(1)), early5=results.mse.where(results.lead.le(5)),
                             late5=results.mse.where(results.lead.ge(16)))
    results.to_csv(OUT / "physical_leads.csv.gz", index=False, compression=GZIP)
    totals = sum(read_json(OUT / k / "receipt.json")["updates"] for k in fits)
    write(OUT / "receipt.json", dict(definition=definition, scoring_code=sha_file(__file__), fits=fits, new_native_denoises=0,
          committed_updates=totals, executed_this_invocation=updates, rows=len(results),
          new_confirmation_opened=0, products={"physical_leads.csv.gz": sha_file(OUT / "physical_leads.csv.gz")}))


if __name__ == "__main__":
    main()
