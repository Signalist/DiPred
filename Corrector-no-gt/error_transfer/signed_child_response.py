"""Learn the signed physical response to a small parent correction from measured child fields."""
import argparse
import json
from pathlib import Path
from time import perf_counter

import pandas as pd
import torch

from flow import CHECKPOINT, Native, sha
from .data import Episodes, ROOT
from .feedback_factor_swap import PULSES, cases_for, cosine, projected
from .fixed_norm_future_residual import AMPLITUDE, FRAMES, SPATIAL, build, direction
from .full_residual_train import atomic_save
from .local_pulse_credit import Trajectory
from .matched_full_score import load
from .parent_innovation_denoising_score import gain_difference

TAG = "signed_child_response"
R = ROOT/"results"
H = 200
STEPS = 240
BATCH = 4
ARMS = ("ordered", "shuffled", "mse")
AXES = (1, 2, 3, 4)
# Units are relative to the observed prefix velocity fluctuation.
RESPONSE_FLOOR = .004


def pack_inputs(ctx, prefix, history, raw, issued):
    center, unit = ctx[:2]
    return torch.cat(((history-center)/unit, (raw-center)/unit, (issued-raw)/unit, (prefix-center)/unit), 1)


@torch.no_grad()
def collect(native, core, data, role, *, case_batches=None, omitted=()):
    records, prefixes, histories, inputs, targets, children = [], [], [], [], [], []
    if case_batches is None:
        case_batches, omitted = cases_for(data, role)
    with Trajectory(native) as trace:
        for batch in case_batches:
            seq = data.load(batch, H)
            prefix = seq[:, :, :FRAMES].contiguous()
            ctx = core.prepare(prefix)
            h = prefix
            for t in range(0, H, FRAMES):
                old = h
                h, raw = trace.issue(core, ctx, old, t)
                if t-FRAMES in PULSES:
                    children.append(h)
                    targets.append(seq[:, :, t+FRAMES:t+2*FRAMES].contiguous())
                if t in PULSES:
                    prefixes.append(prefix)
                    histories.append(h)
                    inputs.append(pack_inputs(ctx, prefix, old, raw, h))
                    records.extend(dict(file=c["file"], condition=c["re"], origin=c["start"], t=t) for c in batch)
        expected = sum(map(len, case_batches))*4*H//FRAMES
        assert trace.calls==expected
    bank = tuple(torch.cat(x) for x in (prefixes, histories, inputs, targets, children))
    assert len({len(x) for x in (*bank, records)})==1
    return pd.DataFrame(records), bank, dict(role=role, files=len({item["file"] for item in records}), omitted=omitted, sample_denoiser_calls=expected)


def proposed(reader, values, unit, reverse=False):
    coarse = reader(values.contiguous(memory_format=torch.channels_last_3d))
    full = coarse.repeat_interleave(SPATIAL, 3).repeat_interleave(SPATIAL, 4)
    delta = direction(full, unit)
    return delta.flip(2) if reverse else delta


def child_rollout(trace, core, prefix, fields, t):
    return trace.issue(core, core.prepare(prefix), fields.contiguous(), t)[0]


def physically_balanced(keys):
    groups = []
    held = sorted(map(float, sorted(keys.condition.unique())[2::3]))
    for _, block in keys[~keys.condition.isin(held)].groupby("t", sort=True):
        groups.append(torch.tensor(block.index.to_list(), device="cuda"))
    return groups, held


def fit(native, core, bank, ids, seed, arm, config, *, reader_factory=None, tag=TAG, reverse_output=True, steps=STEPS):
    torch.manual_seed(seed)
    generator = torch.Generator().manual_seed(seed+19)
    if reader_factory is None:
        assembled, _, _ = build(native, seed, "ordered")
        reader = assembled.read.train()
    else:
        reader = reader_factory(arm).cuda().train()
    optimizer = torch.optim.AdamW(reader.parameters(), lr=.0015, weight_decay=1.e-5)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, steps, eta_min=.00015)
    prefixes, histories, inputs, targets, children = bank
    log, curve, start = [], [], perf_counter()
    with Trajectory(native) as trace:
        for step in range(1, steps+1):
            time = int(torch.randint(len(PULSES), (), generator=generator))
            choices = ids[time]
            rows = choices[torch.randint(len(choices), (BATCH,), generator=generator)]
            prefix, h, input_fields, target, base = [b[rows] for b in (prefixes, histories, inputs, targets, children)]
            unit = core.prepare(prefix)[1]
            r = proposed(reader, input_fields, unit, reverse=reverse_output and arm=="shuffled")
            trials = torch.cat((h+r, h-r))
            branches = child_rollout(trace, core, prefix.repeat(2,1,1,1,1), trials, PULSES[time]+FRAMES)
            plus, minus = branches.chunk(2)
            d = ((plus-minus)*.5)/unit
            e = (target-base)/unit
            mean_square = ((plus-target)/unit).square().mean()
            den = d.square().mean(AXES).clamp_min(RESPONSE_FLOOR**2).sqrt()
            den = den*e.square().mean(AXES).clamp_min(1.e-12).sqrt()
            alignment = ((d*e).mean(AXES)/den).mean()
            # Both arms use actual perturbed child rollouts and the same measured
            # target. One optimizes the antisymmetric response, one actual MSE.
            loss = mean_square if arm=="mse" else -alignment
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            grad = torch.nn.utils.clip_grad_norm_(reader.parameters(), 2., error_if_nonfinite=True)
            optimizer.step()
            scheduler.step()
            log.append((float(mean_square.detach()), float(alignment.detach()), float(grad)))
            if step%80==0:
                m = torch.tensor(log).mean(0)
                row = dict(arm=arm, step=step, mse=float(m[0]), signed_alignment=float(m[1]), grad=float(m[2]),
                           seconds=perf_counter()-start, calls=trace.calls)
                curve.append(row)
                print(row, flush=True)
                log.clear()
        assert trace.calls==8*BATCH*steps
    stem = f"{tag}_{seed}_{arm}"
    atomic_save(dict(config=dict(**config,arm=arm,parameters=sum(x.numel() for x in reader.parameters())),
                     reader=reader.state_dict(), optimizer=optimizer.state_dict(), scheduler=scheduler.state_dict(),
                     curve=curve, rng=generator.get_state(), torch_rng=torch.get_rng_state(),
                     cuda_rng=torch.cuda.get_rng_state_all()), ROOT/"weights"/f"{stem}_resume.pt")
    pd.DataFrame(curve).to_csv(R/f"{stem}_curve.csv", index=False)
    return reader.eval()


@torch.no_grad()
def score(native, core, models, bank, keys, role, *, arms=ARMS, reverse_output=True):
    modes = ("none", *arms, "reverse_ordered", "oracle")
    results = []
    with Trajectory(native) as trace:
        for t, block in keys.groupby("t"):
            rows = block.index.to_list()
            for j in range(0, len(rows), BATCH):
                selected = rows[j:j+BATCH]
                prefix, h, inputs, y, base = [v[selected] for v in bank]
                unit = core.prepare(prefix)[1]
                with torch.enable_grad():
                    leaf = h.detach().requires_grad_()
                    child = child_rollout(trace, core, prefix, leaf, int(t)+FRAMES)
                    oracle, = torch.autograd.grad(child, leaf, grad_outputs=(y-child.detach())/unit)
                online = [proposed(models[arm],inputs,unit,reverse=reverse_output and arm=="shuffled") for arm in arms]
                true = direction(projected(oracle), unit)
                shifts = (torch.zeros_like(true), *online, online[0].flip(2), true)
                issued = torch.cat([h+r for r in shifts])
                nxt = child_rollout(trace, core, prefix.repeat(len(modes),1,1,1,1), issued, int(t)+FRAMES)
                for mode, next_field, d in zip(modes,nxt.split(len(selected)),shifts):
                    mse = (next_field-y).square().mean(AXES)
                    a = cosine(d, true)
                    e0 = (base-y).square().mean(AXES)
                    amount = (d/unit).square().mean(AXES).sqrt()
                    results.append(keys.iloc[selected].assign(role=role,mode=mode,mse=mse.cpu().numpy(),
                                   cosine=a.cpu().numpy(),base_mse=e0.cpu().numpy(),dose=amount.cpu().numpy()))
        calls = len(keys)*4*(len(modes)+1)
        assert trace.calls==calls
    result = pd.concat(results)
    assert result.query('mode!="none"').dose.sub(AMPLITUDE).abs().max()<1.e-6
    return result, calls


def summarize(tab, *, tag=TAG, arms=ARMS):
    results = []
    modes = [(m,"none") for m in (*arms, "reverse_ordered", "oracle")]
    modes.extend(("ordered",m) for m in (*arms[1:],"reverse_ordered"))
    for role, group in tab.groupby("role"):
        stats = group.groupby(["condition","file","mode"]).mse.mean().unstack("mode")
        for name,control in modes:
            points = (-stats).assign(field_energy=stats[control])
            results.append(dict(role=role,candidate=name,control=control,**gain_difference(points,name,control)))
    d = pd.DataFrame(results)
    d.to_csv(R/f"{tag}_paired.csv",index=False)
    geometry = tab.groupby(["role","mode","condition","file"])[["cosine","dose"]].mean()
    geometry = geometry.groupby(level=[0,1,2]).mean().groupby(level=[0,1]).mean()
    geometry.to_csv(R/f"{tag}_geometry.csv")
    print(d.round(5).to_string(index=False), flush=True)
    print(geometry.round(5).to_string(), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed", type=int, default=42)
    opt = p.parse_args()
    native = Native()
    core, digest, _ = load(native, "independent", opt.seed)
    core.requires_grad_(False)
    source = Episodes("dipred", "fit")
    source_keys, source_bank, source_budget = collect(native, core, source, "fit")
    train, held = physically_balanced(source_keys)
    cfg = dict(seed=opt.seed, core=digest, backbone=sha(CHECKPOINT), code=sha(Path(__file__)),
               steps=STEPS, batch=BATCH, held_re=held, source=source_budget, response_floor=RESPONSE_FLOOR,
               training_calls_per_arm=8*BATCH*STEPS)
    models = {arm:fit(native,core,source_bank,train,opt.seed,arm,cfg) for arm in ARMS}
    dev = Episodes("dipred", "dev")
    dev_keys, dev_bank, dev_budget = collect(native, core, dev, "dev")
    subsets = [("dev", dev_keys, dev_bank)]
    mask = source_keys.condition.isin(held)
    for role, select in (("held_re",mask),("fit",~mask)):
        rows = torch.tensor(source_keys.index[select].to_list(),device="cuda")
        subsets.append((role,source_keys.loc[select].reset_index(drop=True),tuple(v[rows] for v in source_bank)))
    tables, counts = [], {}
    for role, keys, bank in subsets:
        rows, counts[role] = score(native,core,models,bank,keys,role)
        tables.append(rows)
    result = pd.concat(tables)
    (R/f"{TAG}_{opt.seed}_budget.json").write_text(json.dumps(dict(**cfg,dev=dev_budget,evaluation_calls=counts),indent=2)+"\n")
    result.to_csv(R/f"{TAG}_files.csv.gz",index=False)
    summarize(result)
