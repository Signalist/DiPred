"""Leave a whole auxiliary forecaster family out of neural error-state training."""

import argparse
import hashlib
import itertools
import json
from pathlib import Path
import subprocess

import numpy as np
import pandas as pd
import torch
from torch import nn

from fit_modal import schedule
from kinematics_data import device, digest
from observed_data import FAMILIES, HERE, Families, build, make_audit

ARMS = ("signed", "unsigned", "shuffled", "disagreement", "motion")
GROUPS = ("canonical_fit", "activity_fit", "canonical_development", "activity_development")
CHECKPOINTS = (120, 240, 400)
TRAIN_ARMS = (*ARMS, "history")
METRICS = ("mse", "dynamic", "lag1")


class Readout(nn.Module):
    def __init__(self):
        super().__init__()
        width = 24
        self.stem = nn.Sequential(nn.Conv2d(67, width, 3, padding=1), nn.SiLU())
        self.near = nn.Sequential(nn.Conv2d(width, width, 3, padding=2, dilation=2), nn.SiLU())
        self.wide = nn.Sequential(nn.Conv2d(width, width, 3, padding=3, dilation=3), nn.SiLU())
        self.read = nn.Conv2d(width, 8, 1)
        nn.init.zeros_(self.read.weight)
        nn.init.zeros_(self.read.bias)

    def forward(self, x):
        near = self.stem(x)
        mid = near + self.near(near)
        state = mid + self.wide(mid)
        value = self.read(state).float().unflatten(1, (2, 4))
        return value, state


def pack(pool, ids, plan, arm):
    """Query features are built from its single point forecast and observed prefix."""
    x = pool["x"][ids]
    obs = x[:, :, :16]
    last = obs[:, :, -1:]
    t = torch.arange(len(x), device=x.device)
    factor = (obs[:, :, -8:] - last).square().mean((1, 2, 3, 4), keepdim=True).sqrt().clamp_min(5e-5)
    temperature = (factor.log()+7).clamp(-4, 7).flatten(1, 2).expand(-1, -1, 32, 64)
    spatial_ref = last.square().mean((1, 2, 3, 4), keepdim=True).sqrt().clamp_min(3e-5)
    prefix = (obs-last).div(factor).asinh().flatten(1, 2)
    base = (last / spatial_ref).asinh().squeeze(2)
    early_motion = obs[:, :, 8:16] - obs[:, :, 7:15]
    if arm == "history":
        center = last.expand(-1, -1, 4, -1, -1)
        location = obs[:, :, 12:16] - last
        change = early_motion[:, :, -4:]
        context = early_motion
    else:
        forecasts = pool["forecast"][ids]
        query, support, peer = plan.T
        center = forecasts[t, 2, query]
        location = center-last
        change = center-torch.cat((last, center[:, :, :-1]), dim=2)
        if arm == "motion":
            context = early_motion
        else:
            support_pred = forecasts[t, :2, support]
            if arm == "disagreement":
                context = forecasts[t, :2, peer] - support_pred
            else:
                real = obs[:, :, 8:16].unflatten(2, (2, 4)).transpose(1, 2)
                context = real-support_pred
                if arm == "unsigned":
                    context = context.abs()
                elif arm == "shuffled":
                    context = context.roll(2, dims=3)
            context = context.transpose(1, 2).reshape(len(x), 2, 8, 32, 64)
    change, location, context = [v.div(factor).asinh().flatten(1, 2) for v in (change, location, context)]
    f = torch.cat((prefix, base, temperature, change, location, context), dim=1)
    assert f.shape[1] == 67
    return f.contiguous(memory_format=torch.channels_last), center, x[:, :, 16:], factor


def relation_plans(fold, state):
    keep = [i for i in range(len(FAMILIES)) if i != fold]
    known = list(itertools.permutations(keep))
    held = [(fold, a, b) for a, b in itertools.permutations(keep, 2)]
    if state == "fit" or state == "known":
        return np.asarray(known)
    if state == "held":
        return np.asarray(held)
    raise ValueError(state)


def audit(aux, pool):
    raw = pool["x"][:4]
    upstream = make_audit(aux, raw)
    changed = raw.clone()
    changed[:, :, 16:] += 2.
    initial = {k: v[:4] for k, v in pool.items()}
    alternate = dict(initial, x=changed)
    valid = torch.tensor(relation_plans(0, "held")[:4], device=raw.device)
    uses = {}
    ids = np.arange(4)
    for arm in TRAIN_ARMS:
        features, points, truth, scale = pack(initial, ids, valid, arm)
        out = pack(alternate, ids, valid, arm)
        assert all(torch.equal(a, b) for a, b in zip((features, points, scale), (out[0], out[1], out[3])))
        assert not torch.equal(truth, out[2])
        if arm in ("signed", "shuffled"):
            uses[arm] = features[:, -16:].reshape(len(ids), 2, 2, 4, 32, 64)
    assert torch.equal(uses["signed"].sort(3).values, uses["shuffled"].sort(3).values)
    assert torch.equal(uses["signed"].roll(2, dims=3), uses["shuffled"])
    for fold in range(len(FAMILIES)):
        assert not (relation_plans(fold, "fit") == fold).any()
        held = relation_plans(fold, "held")
        assert (held[:, 0] == fold).all() and not (held[:, 1:] == fold).any()
    return dict(upstream, readout_withheld_suffix_invariance=list(TRAIN_ARMS),
                shuffled_keeps_each_block_value=True, all_train_fold_ids_exclude_held=True)


def fixed_units(pool, index):
    x = pool["x"][:, :, :16]
    # Fixed train-trajectory normalization. Uses neither query family nor the held label.
    value = (x[:, :, 8:16] - x[:, :, 7:8]).square().mean((1, 2, 3, 4)).cpu().numpy()
    return index.assign(scale=value).groupby(["domain", "file"]).scale.mean().groupby(
        level=0).mean().clip(lower=2e-6).to_dict()


def train(out, arm, fold, pools, indexes, draws, units, seed, checks):
    torch.manual_seed(seed)
    model = Readout().cuda().to(memory_format=torch.channels_last)
    opt = torch.optim.AdamW(model.parameters(), lr=.0015, weight_decay=.0005)
    table = relation_plans(fold, "fit")
    rng = np.random.default_rng(seed + 131)
    event = []
    stem_gradient = None
    window_hash = hashlib.sha256()
    for step, selection in enumerate(draws, 1):
        inputs = []
        for pool, idx in zip(pools, selection):
            ij = table[rng.integers(0, len(table), len(idx))]
            if arm != "history":
                assert not (ij == fold).any()
            window_hash.update(idx.astype(np.int64).tobytes())
            window_hash.update(ij.tobytes())
            inputs.append(pack(pool, idx, torch.as_tensor(ij, device="cuda"), arm))
        feature, center, y, scale = [torch.cat(v) for v in zip(*inputs)]
        norm = torch.cat([s[ix] for s, ix in zip(units, selection)])
        with torch.autocast("cuda", dtype=torch.bfloat16):
            correction, state = model(feature)
        update = scale*correction
        predicted = center+update
        by_lead = (predicted-y).square().mean((1, 3, 4))
        objective = (by_lead.mean(1)/norm).mean()
        if step == 1:
            assert torch.equal(center, predicted)
        opt.zero_grad(set_to_none=True)
        objective.backward()
        if step == 3:
            stem_gradient = float(model.stem[0].weight.grad.norm())
            assert stem_gradient > 0
        grad = torch.nn.utils.clip_grad_norm_(model.parameters(), 3.)
        opt.step()
        with torch.no_grad():
            records = torch.cat((torch.stack((objective, grad, update.square().mean(),
                                               state.float().var(dim=1).mean())), by_lead.mean(0)))
            values = records.cpu().tolist()
            assert np.isfinite(values).all()
        event.append([step, *values])
        if step in checks:
            file = out / f"{arm}_{step}.pt"
            torch.save(model.state_dict(), file)
            print(out.name, arm, step, round(float(np.mean(values[4:])), 8), flush=True)
    pd.DataFrame(event, columns=["step", "loss", "gradient_norm", "correction_energy", "state_variance",
                                 "lead1", "lead2", "lead3", "lead4"]).to_csv(out / f"{arm}_training.csv", index=False)
    return dict(parameters=sum(v.numel() for v in model.parameters()), updates=len(draws),
                third_update_stem_gradient=stem_gradient,
                training_schedule_sha256=window_hash.hexdigest(),
                weights={str(k): digest(out / f"{arm}_{k}.pt") for k in checks})


def validation_plan(n, fold, state, seed):
    plans = relation_plans(fold, state)
    rng = np.random.default_rng(seed + 8009)
    order = rng.permutation(n)
    slot = np.empty(n, dtype=np.int64)
    slot[order] = np.arange(n) % len(plans)
    return torch.as_tensor(plans[slot], device="cuda")


@torch.inference_mode()
def score(pool, index, plan, arm, fold, model, snapshot, state):
    blocks = []
    for i in range(0, len(index), 32):
        ix = np.arange(i, min(i+32,len(index)))
        f, center, y, scale = pack(pool, ix, plan[ix], "motion" if arm in ("raw", "last") else arm)
        if arm == "raw":
            p = center
        elif arm == "last":
            p = pool["x"][ix, :, 15:16].expand_as(center)
        else:
            with torch.autocast("cuda", dtype=torch.bfloat16):
                d,_ = model(f)
            p = center + scale*d
        error = p-y
        correction = p-center
        dynamic = (error-error.mean(2, keepdim=True)).square().mean((1, 2, 3, 4))
        lag = error.diff(dim=2).square().mean((1, 2, 3, 4))
        energy = correction.square().mean((1, 2, 3, 4))
        dot = (correction*(y-center)).mean((1, 2, 3, 4))
        physical = error.square().mean((1,3,4))
        values = torch.column_stack((dynamic,lag,energy,dot,physical)).cpu().numpy()
        assert np.isfinite(values).all()
        frame = index.iloc[ix].copy()
        frame[["dynamic", "lag1", "energy", "dot", "lead1", "lead2", "lead3", "lead4"]] = values
        frame["mse"] = physical.mean(1).cpu().numpy()
        frame["arm"], frame["fold"], frame["state"], frame["step"] = arm, FAMILIES[fold], state, snapshot
        picked = plan[ix].cpu().numpy()
        for col, choices in zip(("query_family", "support_family", "peer_family"), picked.T):
            frame[col] = "none" if arm in ("history","last") else np.array(FAMILIES)[choices]
        blocks.append(frame)
    return pd.concat(blocks, ignore_index=True)


def load_head(path):
    model = Readout().cuda().to(memory_format=torch.channels_last).eval()
    model.load_state_dict(torch.load(path, map_location="cuda", weights_only=True))
    return model


def paired(a,b):
    reference = b.mean()
    if not len(a) or reference <= 0:
        raise ValueError("empty or degenerate paired strata")
    index = np.random.default_rng(420).integers(0,len(a),size=(4000,len(a)))
    sampled = 100*(1-a[index].mean(1)/b[index].mean(1))
    lo,hi = np.quantile(sampled,(.025,.975))
    return dict(trajectories=len(a),gain=100*(1-a.mean()/reference),lower=lo,upper=hi)


def reports(table, out):
    table.to_csv(out/"windows.csv.gz",index=False)
    lead_cols = ["lead1","lead2","lead3","lead4"]
    values = [*METRICS,"energy","dot",*lead_cols]
    dims = ["panel","domain","stratum","fold","state","step","rate","file","arm"]
    by_rate = table.groupby(dims)[values].mean().reset_index()
    files = by_rate.groupby([c for c in dims if c!="rate"])[values].mean().reset_index()
    files.to_csv(out/"files.csv.gz",index=False)
    keys = ["panel","domain","stratum","fold","state","step","arm"]
    files.groupby(keys)[values].mean().to_csv(out/"absolute.csv")
    folders = pd.concat((files,files.groupby([c for c in keys if c!="fold"]+["file"])[values]
                         .mean().reset_index().assign(fold="all")),ignore_index=True)
    compare = []
    for info,g in folders.groupby(keys[:-1]):
        for metric in METRICS:
            wide = g.pivot(index="file",columns="arm",values=metric)
            for ref in sorted(set(wide.columns)-{"signed"}):
                pair = wide[["signed",ref]].dropna()
                compare.append(dict(zip(keys[:-1],info),arm="signed",reference=ref,metric=metric,
                                    **paired(pair.signed.to_numpy(),pair[ref].to_numpy())))
    pd.DataFrame(compare).to_csv(out/"paired.csv",index=False)


def main(args):
    device()
    torch.backends.cudnn.allow_tf32 = True
    aux = Families()
    packed = [build(group, aux) for group in GROUPS]
    pools,indexes,receipts = map(list,zip(*packed))
    assert [len(i) for i in indexes] == [2199,90,372,42]
    train_files = set.union(*(set(zip(i.domain,i.file)) for i in indexes[:2]))
    held_files = set.union(*(set(zip(i.domain,i.file)) for i in indexes[2:]))
    assert train_files.isdisjoint(held_files)
    audit_ = audit(aux,pools[3])
    for j,index in enumerate(indexes):
        index["panel"] = "canonical" if j%2==0 else "activity"
        if j%2==0:
            index["stratum"] = "canonical"
    root = args.out / str(args.seed)
    root.mkdir(parents=True, exist_ok=True)
    checks = tuple(sorted({args.steps,*[s for s in CHECKPOINTS if s<args.steps]}))
    draws = schedule(indexes[0],indexes[1],args.steps,args.seed)
    physical_units = fixed_units(pools[0],indexes[0])
    units = [torch.as_tensor(i.domain.map(physical_units).to_numpy(),
                             device="cuda",dtype=torch.float32) for i in indexes[:2]]
    assert all(u.isfinite().all() for u in units)
    training = {}
    assignments = {}
    if args.eval_only:
        training = json.loads((root/"fit.json").read_text())["training"]
    else:
        for fold,name in enumerate(FAMILIES):
            current = root / name
            current.mkdir(exist_ok=True)
            training[name] = {arm:train(current,arm,fold,pools[:2],indexes[:2],draws,units,args.seed,checks)
                              for arm in ARMS}
        past = root/"history"
        past.mkdir(exist_ok=True)
        training["history"] = {"history":train(past,"history",0,pools[:2],indexes[:2],
                                               draws,units,args.seed,checks)}
    info = dict(code=digest(Path(__file__)), architecture="67 channels, 24 hidden, local dilation 1/2/3",
                provenance=receipts, train_original_files=len(train_files), development_original_files=len(held_files),
                audit=audit_, training=training, seed=args.seed, steps=args.steps,
                physical_scales=physical_units, checks=checks, no_original_future_targets=True,
                native_calls=0, confirmation_files_opened=0)
    if not args.eval_only:
        (root/"fit.json").write_text(json.dumps(info,indent=2)+"\n")
    frames = []
    for fold,name in enumerate(FAMILIES):
        for pool,index in zip(pools[2:],indexes[2:]):
            for state in ("held","known"):
                plan = validation_plan(len(index),fold,state,179)
                panel = index.panel.iloc[0]
                assignments["/".join((name,panel,state))] = hashlib.sha256(plan.cpu().numpy().tobytes()).hexdigest()
                for check in checks:
                    if state=="known" and check!=args.steps:
                        continue
                    for arm in (*TRAIN_ARMS,"raw","last"):
                        if arm in ("raw","last"):
                            model = None
                        else:
                            source = "history" if arm=="history" else name
                            weight_path = root/source/f"{arm}_{check}.pt"
                            assert digest(weight_path)==training[source][arm]["weights"][str(check)]
                            model = load_head(weight_path)
                        frames.append(score(pool,index,plan,arm,fold,model,check,state))
                print("scored",name,panel,state,flush=True)
    reports(pd.concat(frames,ignore_index=True),root)
    info.update(held_evaluation_family_assignment=assignments, fits_done=True, results_observed=True,
                command=subprocess.list2cmdline(["python",Path(__file__).name,"--seed",str(args.seed),
                                                  "--steps",str(args.steps)]))
    (root/"receipt.json").write_text(json.dumps(info,indent=2)+"\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",default=HERE/"screen",type=Path)
    p.add_argument("--seed",type=int,default=42)
    p.add_argument("--steps",type=int,default=400)
    p.add_argument("--eval-only",action="store_true")
    main(p.parse_args())
