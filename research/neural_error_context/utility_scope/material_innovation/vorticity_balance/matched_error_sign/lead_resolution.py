"""Separate temporal action resolution from allowable information and model size."""
import csv
import inspect
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F

from acquire import save
from acquire_poitiers import sha_file, write
from condition_issue import RECEIPT as TANGENT, load_tangents
from condition_readout import ready, support_fields
from dynamic_action import directions
from episode_data import Support
from load_signal import measured_fold, source_provenance
from native_opportunity import center, tiles
from observed_attention import rows as physical_rows
from ridge_data import FOLDS, SCALE, fold_arrays
from run_innovations import read_json
from sampling_context.score_context import boot, gain
from scale_screen import binding
from score_external import GZIP, METRICS
from train_prefix import configure
from train_ridge import BATCH

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "lead"
LOCK = OUT / "definition.json"
STEPS = (180, 360)
SEED = 42
ARMS = {"lead_tangent": "aligned", "block_tangent": "aligned", "lead_point": "point_change",
        "lead_history": "zero_native"}
RIVALS = (*tuple(ARMS)[1:], "fixed_history", "native", "simple_refit", "strong_direct", "ordinary_ridge", "empirical", "fforma6")


class LeadCoefficient(nn.Module):
    def __init__(self, inputs):
        super().__init__()
        self.query = nn.Conv3d(inputs, 16, (3, 1, 1), padding=(1, 0, 0))
        self.read = nn.Conv3d(16, 1, 1)
        nn.init.zeros_(self.read.weight)
        nn.init.zeros_(self.read.bias)

    def forward(self, data, blocked):
        logits = self.read(F.silu(self.query(data)))
        if blocked:
            logits = logits.unflatten(2, (5, 4)).mean(3).repeat_interleave(4, dim=2)
        return logits.tanh()


def inputs(available, direction):
    queries, keys, errors = available
    n = len(direction)
    def evidence(a, pool):
        return F.avg_pool3d(a, pool).reshape(n, -1, 4, 8).unsqueeze(2).expand(-1, -1, 20, -1, -1)
    signals = [F.avg_pool3d(queries, (1, 4, 4)),
               evidence(keys, (4, 4, 4)), evidence(errors, (1, 4, 4)),
               F.avg_pool3d(direction / SCALE, (1, 8, 8))]
    return torch.cat(signals, 1).contiguous()


def correction(d, a):
    q = a.repeat_interleave(8, 3).repeat_interleave(8, 4)
    return center(q * d)


@torch.no_grad()
def verifier(batch, d, a, blocked):
    target = batch.target.double() - batch.anchor.double()
    ref = target.square().mean((1, 2, 3, 4))
    phi = (tiles(center(target)) * tiles(d.double())).mean(-1).unflatten(-1, (4, 8)).unsqueeze(1)
    if blocked:
        phi = phi.unflatten(2, (5, 4)).mean(3).repeat_interleave(4, dim=2)
    q = correction(d, a).double()
    replacement = correction(d, a.abs() * phi.sign().float()).double()
    norm = lambda v: v.mean((1, 2, 3, 4))
    skill = torch.stack((norm((a.sign() == phi.sign()) * phi.abs()), norm(phi.abs()),
                         ref, norm((target - q).square()), norm((target - replacement).square()),
                         norm(2 * target * q), norm(q.square())), dim=1)
    return skill.cpu().tolist()


def fit(arm, features, d, batch, order, folder):
    folder.mkdir(exist_ok=True)
    blocked = arm.startswith("block")
    torch.manual_seed(SEED)
    model = LeadCoefficient(features.shape[1]).cuda()
    note = folder / "receipt.json"
    if note.exists():
        q = read_json(note)
        assert q["binding"] == sha_file(LOCK) and read_json(folder / "order.json") == order
        assert all(q["products"][k.name] == sha_file(k) for k in folder.iterdir() if k != note)
        return
    assert len(order) == STEPS[-1]
    optimizer = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=5e-4)
    measurements = []
    for step, ids in enumerate(order, 1):
        a = model(features[ids], blocked)
        q = correction(d[ids], a)
        if step == 1:
            assert q.abs().max() == 0
        err = ((batch.anchor[ids] + q - batch.target[ids]) / SCALE).square()
        loss = err.mean()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        grad = torch.nn.utils.clip_grad_norm_(model.parameters(), 1).item()
        state_grad = model.query.weight.grad.norm().item()
        optimizer.step()
        if step in (1, 2) or step % 20 == 0:
            measurements.append((step, loss.item(), err[:, :, :1].mean().item(), err[:, :, :5].mean().item(),
                                 err[:, :, -5:].mean().item(), a.var().item(), q.square().mean().item(), grad, state_grad))
        if step in STEPS:
            save(model.state_dict(), folder / f"step{step}.pt")
    assert np.isfinite(measurements).all() and measurements[1][-1] > 0
    with (folder / "training.csv").open("w") as f:
        w = csv.writer(f)
        w.writerow(("step", "physical_scaled_loss", "first", "early5", "late5", "coefficient_var",
                    "correction_energy", "gradient", "state_gradient"))
        w.writerows(measurements)
    write(folder / "order.json", order)
    write(note, dict(binding=sha_file(LOCK), updates=len(order), observed_examples=sum(len(ids) for ids in order),
          blocked=blocked, params=sum(p.numel() for p in model.parameters()),
          products={k.name: sha_file(k) for k in folder.iterdir()}))


@torch.no_grad()
def forecast(arm, step, folder, features, direction):
    assert read_json(folder / "receipt.json")["binding"] == sha_file(LOCK)
    p = folder / f"step{step}.pt"
    assert read_json(folder / "receipt.json")["products"][p.name] == sha_file(p)
    m = LeadCoefficient(features.shape[1]).cuda().eval()
    m.load_state_dict(torch.load(p, map_location="cuda", weights_only=True))
    coeff = m(features, arm.startswith("block"))
    return correction(direction, coeff), coeff


def report(rows, signs):
    raw = pd.DataFrame(rows)
    identity = ["file", "origin", "rate", "arm", "checkpoint"]
    assert not raw.duplicated([*identity, "lead"]).any() and raw.groupby(identity).lead.nunique().eq(20).all()
    raw = raw.assign(first=raw.mse.where(raw.lead.eq(1)), early5=raw.mse.where(raw.lead.le(5)),
                     late5=raw.mse.where(raw.lead.ge(16)))
    raw.to_csv(OUT / "physical_leads.csv.gz", index=False, compression=GZIP)
    paired = []
    for rate, r in ((0, raw), *raw.groupby("rate")):
        for step, d in r.groupby("checkpoint"):
            for metric in METRICS:
                group = d.groupby(["file", "group", "arm"])[metric].mean().unstack()
                assert len(group) == 16
                for ref in RIVALS:
                    paired.append(dict(rate=rate, checkpoint=step, arm="lead_tangent", reference=ref, metric=metric,
                                      **boot(group[["lead_tangent", ref]], gain)))
    p = pd.DataFrame(paired)
    p.to_csv(OUT / "paired.csv", index=False)
    print(p.query('rate==0 and checkpoint==360 and metric in ["mse","dynamic"]')
          [["metric", "reference", "effect_pct", "file_lo", "file_hi"]].to_string(index=False), flush=True)
    signed = pd.DataFrame(signs)
    signed.to_csv(OUT / "sign_windows.csv", index=False)
    sign_summary = []
    for (rate, step, arm), z in pd.concat((signed, signed.assign(rate=0))).groupby(["rate", "checkpoint", "arm"]):
        f = z.groupby(["file", "group"])[["hit", "mass", "base", "actual", "oracle_sign", "alignment", "energy"]].mean()
        sign_summary.append(dict(rate=rate, checkpoint=step, arm=arm, **f.mean().to_dict(),
                                 signed_hit=f.hit.mean()/f.mass.mean(), **boot(f[["oracle_sign", "base"]], gain)))
    pd.DataFrame(sign_summary).to_csv(OUT / "sign_summary.csv", index=False)
    return len(raw), len(signed)


def main():
    configure()
    torch.set_num_threads(4)
    OUT.mkdir(exist_ok=True)
    helper = Support()
    proof = dict(code=sha_file(Path(__file__)), issue=sha_file(TANGENT), protocol=sha_file(ROOT / "LEAD_RESOLUTION.md"),
                 ready=sha_file(Path(inspect.getfile(ready))), directions=sha_file(Path(inspect.getfile(directions))),
                 source=source_provenance(), seeds=[SEED], folds=[list(f) for f in FOLDS], arms=ARMS, checkpoints=list(STEPS))
    if LOCK.exists():
        assert proof == read_json(LOCK)
    else:
        write(LOCK, proof)
    blob, y, previous = binding()
    cache = load_tangents()
    assert blob["rows"] == cache["rows"]
    rows, signs = [], []
    for fold, group in enumerate(FOLDS):
        ids = fold_arrays(blob["rows"], group)
        source, held = [measured_fold(blob, y, previous, fold, SEED, True, part) for part in ("fit", "held")]
        lists = []
        for q, index in zip((source, held), ids):
            vectors = directions(q, {k: v[index].cuda() for k, v in cache["fields"].items()})
            support = support_fields(q.observed, helper)
            features = {key: inputs(ready(q, vectors[key], key, support), vectors[key]) for key in set(ARMS.values())}
            lists.append((vectors, features))
        (td, tz), (hd, hz) = lists
        rng = np.random.default_rng(SEED)
        order = [rng.choice(len(source.rows), BATCH, replace=False).tolist() for _ in range(STEPS[-1])]
        for arm, key in ARMS.items():
            fit(arm, tz[key], td[key], source, order, OUT / f"fold{fold}_{arm}")
        fields = {k: v.cpu() for k, v in held.competitors.items()}
        fields.update(fixed_history=held.anchor.cpu(), native=held.native.cpu())
        for step in STEPS:
            for arm, key in ARMS.items():
                d = hd[key]
                q, coeff = forecast(arm, step, OUT / f"fold{fold}_{arm}", hz[key], d)
                assert q.mean(2).abs().max() < 1e-7
                fields[arm] = (held.anchor + q).cpu()
                for meta, vals in zip(held.rows, verifier(held, d, coeff, arm.startswith("block"))):
                    signs.append(dict(arm=arm, checkpoint=step, **{k: meta[k] for k in ("file", "rate", "group", "origin")},
                                      **dict(zip(("hit","mass","base","actual","oracle_sign","alignment","energy"), vals))))
            rows.extend(physical_rows(held, fields, SEED, step))
        print("fold", fold, "complete", flush=True)
    n, s = report(rows, signs)
    write(OUT / "receipt.json", dict(binding=sha_file(LOCK), rows=n, sign_windows=s, updates=len(ARMS)*len(FOLDS)*STEPS[-1],
          new_denoises=0, new_confirmation=0, fits={p.parent.name: sha_file(p) for p in OUT.glob("*/receipt.json")},
          products={p.name: sha_file(p) for p in OUT.glob("*.csv*")}))


if __name__ == "__main__":
    main()
