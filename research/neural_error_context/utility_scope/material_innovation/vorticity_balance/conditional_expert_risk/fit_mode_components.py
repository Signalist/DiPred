"""Compare temporally orthogonal residual actions on the same fixed two-expert blend."""

from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch
from torch import nn

from acquire_poitiers import sha_file, write
from data_band import MatchedWindows
from episode_model import UNIT
from expert_risk import RiskOperator, cells, context, field_map
from fit_episode import strategy
from fit_hidden import signed_rows
from fit_horizon_state import save_receipt, verify
from fit_joint_risk import ROOT as PARENT, HISTORY_FITS, NATIVE_FITS, DUAL_RUN, ORDER, by_rate, forecasts, geometry_source
from fit_measured_scope import with_columns
from fit_medium_transfer import records
from fit_pair_state import load
from hidden_cache import RECORD, HiddenArchive, tensor_keys
from ridge_data import FOLDS
from run_innovations import read_json
from score_external import GZIP
from train_prefix import configure

ROOT = PARENT / "mode_components"
ARMS = ("mean_dynamic", "two_halves", "mean_dynamic_empty")
TAGS = ("mean_dynamic", "two_halves")
STEPS = (240, 480)
MAX = .65


def directions(delta, tag):
    if tag == "two_halves":
        q = delta.clone()
        q[:, :, 10:] = 0
    else:
        q = delta.mean(dim=2, keepdim=True).expand_as(delta)
    return torch.stack((q, delta - q), dim=1)


def statistics(data, y, tag):
    basis = directions(data.direction, tag)
    error = y - data.anchor
    q = torch.cat([cells(d * error).mean(2) for d in basis.unbind(dim=1)], dim=1) / UNIT ** 2
    d = torch.cat([cells(d.square()).mean(2) for d in basis.unbind(dim=1)], dim=1) / UNIT ** 2
    c = cells(basis[:, 0].double() * basis[:, 1].double()).mean(2).abs()
    tolerance = 5e-6 * (d[:, :1] * d[:, 1:]).sqrt() * UNIT ** 2 + 2e-9
    assert (c <= tolerance).all(), (c.max().item(), tolerance.max().item())
    return basis, q, d


def add(data, basis, weights):
    local = weights.expand(-1, -1, *data.energy.shape[-2:])
    return data.anchor + (basis * field_map(local).unsqueeze(2).unsqueeze(3)).sum(1)


class ModeOperator(RiskOperator):
    def forward(self, feature, support, weight, energy, prior):
        history = self.support(support).unsqueeze(2).expand(-1, -1, feature.shape[2], -1, -1)
        state = self.hidden(torch.cat((self.query(feature), history), dim=1)).mean(dim=2, keepdim=True)
        coef = MAX * self.head(state).squeeze(2).tanh()
        return coef, state


@torch.inference_mode()
def predict(net, data, tag):
    mode = "joint_empty" if tag.endswith("empty") else "joint_signed"
    return torch.cat([net(*data.view(ids, mode))[0] for ids in torch.arange(len(data)).split(8)])


def wave_source(q, d, meta):
    rows = {}
    relative = q.new_tensor(1 / meta.file.map(meta.file.value_counts()).to_numpy())[:, None, None, None]
    for rate in (1, 2):
        use = meta.rate.to_numpy() == rate
        zx, zy = ((x[use] * relative[use]).mean((0, 2, 3)) for x in (q, d))
        rows[rate] = (zx / zy.clamp_min(1e-9)).clamp(-MAX, MAX)
    return rows


def fit(out, train, y, basis, q, d, order, hold, arm, identity):
    if (out / "receipt.json").exists():
        assert verify(out)["definition"] == identity
        return
    out.mkdir(exist_ok=True, parents=True)
    torch.manual_seed(42)
    net = ModeOperator().cuda()
    opt = torch.optim.AdamW(net.parameters(), lr=.00065, weight_decay=.001)
    mode = "joint_empty" if arm.endswith("empty") else "joint_signed"
    mse0 = (train.anchor - y).square().mean((1, 2, 3, 4))
    trace, val = [], []
    start = perf_counter()
    for step, ix in enumerate(order, 1):
        gain, state = net(*train.view(ix, mode))
        energy = gain.square() * d[ix]
        benefit = 2 * gain * q[ix]
        mse = mse0[ix].mean() + (energy - benefit).sum(1).mean() * UNIT ** 2
        opt.zero_grad(set_to_none=True)
        (mse / UNIT ** 2).backward()
        norm = nn.utils.clip_grad_norm_(net.parameters(), .8)
        qgrad = net.query[0].weight.grad.norm()
        sgrad = net.support[0].weight.grad.norm()
        hgrad = net.hidden[0].weight.grad.norm()
        with torch.no_grad():
            pred = train.anchor[ix] + (basis[ix] * field_map(gain).unsqueeze(2).unsqueeze(3)).sum(1)
            physical = (pred - y[ix]).square()
            if step in (1, 2, 240, 480):
                torch.testing.assert_close(mse, physical.mean(), rtol=2e-5, atol=3e-9)
        if step == 1:
            assert torch.equal(train.anchor[ix], pred) and net.head.weight.grad.norm() > 0
        if step == 2:
            assert qgrad > 0 and hgrad > 0
            if mode != "joint_empty":
                assert sgrad > 0
        opt.step()
        stats = (mse, physical[:, :, 0].mean(), physical[:, :, :5].mean(), physical[:, :, -5:].mean(),
                 state.var(), energy[:, 0].mean() * UNIT ** 2, energy[:, 1].mean() * UNIT ** 2,
                 benefit[:, 0].mean() * UNIT ** 2, benefit[:, 1].mean() * UNIT ** 2, norm, qgrad, sgrad, hgrad)
        trace.append([step, perf_counter()-start, *torch.stack(stats).detach().cpu().tolist()])
        if step in STEPS:
            torch.save(net.state_dict(), out / f"step{step}.pt")
            for p, x, store in hold:
                b = store[("mean_dynamic" if arm == "mean_dynamic_empty" else arm)][0]
                result = add(x, b, predict(net, x, arm))
                v = pd.DataFrame((result - p.data["y"]).square().mean((1, 3, 4)).cpu().numpy())
                lead = v.groupby(p.data["rows"].file.to_numpy()).mean().mean()
                val.append([step, p.scope, lead.mean(), lead.iloc[0], lead.iloc[:5].mean(), lead.iloc[-5:].mean()])
    log = pd.DataFrame(trace, columns=("step", "seconds", "mse", "first", "early5", "late5", "state_var",
                                      "first_energy", "second_energy", "first_alignment", "second_alignment",
                                      "gradient", "query_grad", "support_grad", "hidden_grad"))
    assert np.isfinite(log.to_numpy()).all()
    log.to_csv(out / "train.csv", index=False)
    pd.DataFrame(val, columns=("step", "scope", "mse", "first", "early5", "late5")).to_csv(out / "validation.csv",
                                                                                       index=False)
    save_receipt(out, "receipt.json", definition=identity, arm=arm, updates=len(order), new_native_denoises=0,
                 parameters=sum(v.numel() for v in net.parameters()), new_confirmation_opened=0)


def load_mode(out, step):
    path = out / f"step{step}.pt"
    assert sha_file(path) == read_json(out / "receipt.json")["products"][path.name]
    model = ModeOperator().cuda().eval()
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    return model


def run():
    bank, archive = MatchedWindows(), HiddenArchive()
    root = ROOT / "42_480"
    root.mkdir(exist_ok=True, parents=True)
    definition = root / "definition.json"
    files = ("fit_mode_components.py", "MODE_COMPONENTS.md", "expert_risk.py", "fit_joint_risk.py")
    identity = dict(code={k: sha_file(PARENT / k) for k in files}, source=bank.provenance,
                    native=sha_file(RECORD / "receipt.json"), forecast=sha_file(DUAL_RUN / "receipt.json"),
                    history=sha_file(HISTORY_FITS / "receipt.json"), experts=sha_file(NATIVE_FITS / "receipt.json"),
                    draws=sha_file(ORDER / "receipt.json"), arms=list(ARMS))
    if not definition.exists():
        write(definition, identity)
    assert identity == read_json(definition)
    result, bounds, terms, coeff, receipts = [], [], [], [], {}
    for f in range(len(FOLDS)):
        a, _, targets, matching, _, cutoff, *_ = bank.fold(f)
        base, proxy = strategy("measured", f, 42, cutoff)
        models = [load(k / str(f) / "pair_mse", 960) for k in (NATIVE_FITS, HISTORY_FITS)]
        source, y, w, scale, _, ids = geometry_source(f, models, archive, base, proxy, a, matching)
        meta = a.data["rows"].iloc[ids]
        pieces = {tag: statistics(source, y, tag) for tag in TAGS}
        weights = {k: wave_source(q, d, meta) for k, (_, q, d) in pieces.items()}
        for k, v in weights.items():
            coeff.extend(dict(fold=f, rate=i, kind=k, coefficient0=p[0], coefficient1=p[1])
                         for i, p in ((i, c.tolist()) for i, c in v.items()))
        window_keys = set(tensor_keys(a.data["x"][ids]))
        held = []
        for p in targets:
            assert window_keys.isdisjoint(tensor_keys(p.data["x"]))
            roster = p.data["rows"]
            z, m, d = forecasts(p, slice(None), archive, base, proxy, models)
            x = context(z, m, d, by_rate(roster, w).clamp(0, 1), by_rate(roster, scale))
            found = {tag: statistics(x, p.data["y"], tag) for tag in TAGS}
            held.append((p, x, found))
            records(result, p, f, "source_lead_blend", 0, 42, x.anchor.cpu())
            for k, (b, q, e) in found.items():
                coeffs = torch.stack([weights[k][r] for r in roster.rate])[:, :, None, None]
                records(result, p, f, f"source_{k}", 0, 42, add(x, b, coeffs).cpu())
                oracle = (q / e.clamp_min(1e-9)).clamp(-MAX, MAX)
                records(bounds, p, f, f"oracle_{k}", 0, 42, add(x, b, oracle).cpu())
        order = read_json(ORDER / str(f) / "direct_moment" / "order.json")
        assert len(order) == STEPS[-1]
        for arm in ARMS:
            mode = ("mean_dynamic" if arm == "mean_dynamic_empty" else arm)
            path = root / str(f) / arm
            fit(path, source, y, *pieces[mode], order, held, arm, sha_file(definition))
            receipts[f"{f}/{arm}"] = sha_file(path / "receipt.json")
            for step in STEPS:
                net = load_mode(path, step)
                for p, x, store in held:
                    gain = predict(net, x, arm)
                    basis = store[mode][0]
                    point = add(x, basis, gain)
                    records(result, p, f, arm, step, 42, point.cpu())
                    if step == STEPS[-1]:
                        for j in (0, 1):
                            increment = basis[:, j] * field_map(gain[:, j:j+1]).unsqueeze(2)
                            signed_rows(terms, p, arm, f"part_{j}", f, 42, step, (x.anchor + increment).cpu(),
                                        increment.cpu())
            print(f"Fold {f} {arm}: complete orthogonal action test.", flush=True)
    key = ["scope", "file", "boundary", "rate", "arm", "checkpoint", "seed"]
    for filename, items in (("physical_leads.csv.gz", result), ("oracle_leads.csv.gz", bounds)):
        frame = with_columns(pd.DataFrame(items))
        assert not frame.duplicated(key + ["lead"]).any() and frame.groupby(key).lead.nunique().eq(20).all()
        frame.to_csv(root / filename, index=False, compression=GZIP)
    pd.DataFrame(terms).to_csv(root / "signed_utility.csv.gz", index=False, compression=GZIP)
    pd.DataFrame(coeff).to_csv(root / "source_coefficients.csv", index=False)
    save_receipt(root, "receipt.json", definition=sha_file(definition), fits=receipts, updates=len(receipts)*STEPS[-1],
                 new_native_denoises=0, new_confirmation_opened=0)


if __name__ == "__main__":
    configure()
    torch.backends.cuda.matmul.allow_tf32 = False
    run()
