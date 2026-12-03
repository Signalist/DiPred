"""Test learned origin-dependent child errors before constructing a deployable relay."""
import argparse
import json
from pathlib import Path
from time import perf_counter

import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F

from flow import CHECKPOINT, Native, sha
from .data import Episodes, ROOT
from .feedback_factor_swap import HORIZON, OFFSETS, PULSES, cases_for, cosine, projected
from .fixed_norm_future_residual import AMPLITUDE, SPATIAL, direction
from .full_residual_train import atomic_save
from .local_pulse_credit import Trajectory
from .matched_full_score import load
from .parent_innovation_denoising_score import gain_difference

TAG = "child_error_forecast_probe"
R = ROOT/"results"
ARMS = ("velocity", "latent", "level")
MODES = ("none", *ARMS, "oracle")
FRAMES = 20
STEPS = 320
WIDTH = 22
PAIRS_PER_BATCH = 4
AXES = (1, 2, 3, 4)
CONTRAST_WEIGHT = 3.


def pool(x):
    return F.avg_pool3d(x, (1, SPATIAL, SPATIAL))


def normalize(x):
    return x*x.square().mean((2, 3), keepdim=True).clamp_min(1.e-6).rsqrt()


class ErrorReader(nn.Module):
    def __init__(self):
        super().__init__()
        self.condition = nn.Sequential(nn.Conv2d(48, WIDTH, 1), nn.SiLU())
        self.frame = nn.Sequential(nn.Conv3d(8, WIDTH, 3, padding=1), nn.SiLU(),
                                   nn.Conv3d(WIDTH, WIDTH, 3, padding=1), nn.SiLU())
        self.decode = nn.Sequential(nn.Conv3d(WIDTH, WIDTH, (3, 1, 1), padding=(1, 0, 0)), nn.SiLU(),
                                    nn.Conv3d(WIDTH, 2, 1))
        nn.init.normal_(self.decode[-1].weight, std=.015)
        nn.init.zeros_(self.decode[-1].bias)

    def forward(self, fields, context):
        local = self.frame(fields.contiguous(memory_format=torch.channels_last_3d))
        return self.decode((local+self.condition(context)[:, :, None]).contiguous(memory_format=torch.channels_last_3d))


def contexts(ctx, prefix, history, raw, issued, last_feature):
    center, unit = ctx[:2]
    values = [(v-center)/unit for v in (prefix, history, raw, issued)]
    v = pool(torch.cat(values, 1))
    raw_c = v[:, 4:6]
    h_c = v[:, 6:8]
    velocity = torch.cat((raw_c.flatten(1, 2), raw_c.mean(2), h_c.mean(2),
                          raw_c.std(2, unbiased=False), h_c.std(2, unbiased=False)), 1)
    latent = F.avg_pool2d(last_feature, SPATIAL)
    assert velocity.shape==latent.shape and velocity.shape[1]==48
    return v, normalize(velocity), normalize(latent)


@torch.no_grad()
def collect(native, data, role, model):
    samples, fields, velocity, latent, residual = [], [], [], [], []
    quartets, omitted = cases_for(data, role)
    with Trajectory(native) as trace:
        last = []
        def capture(_, args):
            if trace.stages[-1] == 0:
                last.append(args[0])
        handle = native.net.net.out.register_forward_pre_hook(capture)
        try:
            for batch in quartets:
                seq = data.load(batch, HORIZON)
                prefix = seq[:, :, :FRAMES].contiguous()
                ctx = model.prepare(prefix)
                h = prefix
                for t in range(0, HORIZON, FRAMES):
                    last.clear()
                    previous = h
                    h, raw = trace.issue(model, ctx, previous, t)
                    assert len(last)==1
                    if t-FRAMES in PULSES:
                        target = seq[:, :, t+FRAMES:t+2*FRAMES]
                        residual.append(pool((target-h)/ctx[1]).contiguous())
                    if t in PULSES:
                        a,b,c = contexts(ctx, prefix, previous, raw, h, last[0])
                        fields.append(a)
                        velocity.append(b)
                        latent.append(c)
                        samples.extend(dict(file=item["file"], condition=item["re"], origin=item["start"], t=t)
                                       for item in batch)
        finally:
            handle.remove()
        calls = len(quartets)*len(OFFSETS)*4*HORIZON//FRAMES
        assert trace.calls==calls
    tensors = [torch.cat(a) for a in (fields, velocity, latent, residual)]
    assert len(samples)==len(tensors[-1])
    return pd.DataFrame(samples), tensors, dict(eligible=len(quartets), omitted=omitted, sample_denoiser_calls=calls)


def split_source(keys):
    conditions = sorted(keys.condition.unique())
    held = set(conditions[2::3])
    # All four releases remain grouped in the bank. The distant-origin pairs
    # share a file, cutoff and physical lead, while retaining distinct observations.
    valid = keys[~keys.condition.isin(held)].index.to_list()
    pairs = [(i,i+2) for i in valid if i%4 in (0,1)]
    assert pairs and all(keys.loc[i,"file"]==keys.loc[j,"file"] and keys.loc[j,"origin"]-keys.loc[i,"origin"]==400
                         for i,j in pairs)
    return torch.tensor(pairs, device="cuda"), sorted(map(float, held))


def reader_input(bank, arm):
    fields, velocity, latent, target = bank
    return fields, velocity if arm=="velocity" else latent, target


@torch.no_grad()
def prediction_rows(model, arm, bank, keys, role):
    fields, context, target = reader_input(bank, arm)
    estimates = []
    for j in range(0, len(keys), 8):
        estimates.append(model(fields[j:j+8], context[j:j+8]))
    predicted = torch.cat(estimates)
    delta = predicted-target
    wave = delta-delta.mean(2, keepdim=True)
    centered = target-target.mean(2, keepdim=True)
    pair_dim = (-1, len(OFFSETS), *target.shape[1:])
    y0, y1, y2, y3 = target.reshape(pair_dim).unbind(1)
    d0, d1, d2, d3 = delta.reshape(pair_dim).unbind(1)
    e_pair = torch.stack((d2-d0, d3-d1, d2-d0, d3-d1), 1).flatten(0, 1)
    y_pair = torch.stack((y2-y0, y3-y1, y2-y0, y3-y1), 1).flatten(0, 1)
    cols = ("mse", "target_power", "wave_mse", "wave_power", "difference_mse", "difference_power", "cosine")
    stats = torch.stack((delta.square().mean(AXES), target.square().mean(AXES), wave.square().mean(AXES),
                         centered.square().mean(AXES), e_pair.square().mean(AXES), y_pair.square().mean(AXES),
                         cosine(predicted, target)), dim=1)
    return keys.assign(role=role, arm=arm, **dict(zip(cols, stats.cpu().numpy().T)))


def fit(arm, bank, pairs, seed, config):
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed+30)
    model = ErrorReader().cuda()
    optimizer = torch.optim.AdamW(model.parameters(), lr=.0012, weight_decay=1.e-5)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, STEPS, eta_min=.00012)
    fields, context, target = reader_input(bank, arm)
    curve, log = [], []
    start = perf_counter()
    for step in range(1, STEPS+1):
        rows = pairs[torch.randint(len(pairs), (PAIRS_PER_BATCH,), generator=gen)].flatten()
        error = model(fields[rows], context[rows])-target[rows]
        left, right = error.unflatten(0, (-1, 2)).unbind(1)
        level = ((left+right)*.5).square().mean()
        contrast = ((left-right)*.5).square().mean()
        loss = level+(1. if arm=="level" else CONTRAST_WEIGHT)*contrast
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2., error_if_nonfinite=True)
        optimizer.step()
        scheduler.step()
        log.append((float(level.detach()), float(contrast.detach())))
        if step%80==0:
            mean = torch.tensor(log).mean(0)
            curve.append(dict(arm=arm, step=step, mean_loss=float(mean[0]), contrast_loss=float(mean[1]),
                              seconds=perf_counter()-start))
            log.clear()
    stem = f"{TAG}_{seed}_{arm}"
    atomic_save(dict(config=dict(**config, arm=arm, parameters=sum(v.numel() for v in model.parameters())),
                     model=model.state_dict(), optimizer=optimizer.state_dict(), scheduler=scheduler.state_dict(),
                     curve=curve, rng=gen.get_state(), torch_rng=torch.get_rng_state(),
                     cuda_rng=torch.cuda.get_rng_state_all()), ROOT/"weights"/f"{stem}_resume.pt")
    pd.DataFrame(curve).to_csv(R/f"{stem}_curve.csv", index=False)
    return model.eval()


@torch.no_grad()
def intervene(native, core, learners, dev, bank, keys):
    vectors = {}
    for arm, reader in learners.items():
        fields, context, _ = reader_input(bank, arm)
        vectors[arm] = torch.cat([reader(fields[j:j+8], context[j:j+8]) for j in range(0,len(keys),8)])
    trials, n = [], 0
    quartets, _ = cases_for(dev, "dev")
    with Trajectory(native) as trace:
        for batch in quartets:
            seq = dev.load(batch, HORIZON)
            prefix = seq[:, :, :FRAMES].contiguous()
            unit = core.prepare(prefix)[1]
            ctx = core.prepare(prefix)
            repeat = core.prepare(prefix.repeat(len(MODES), 1, 1, 1, 1))
            h = prefix
            for t in range(0, HORIZON, FRAMES):
                h, _ = trace.issue(core, ctx, h, t)
                if t not in PULSES:
                    continue
                selected = keys.iloc[n:n+len(batch)]
                assert list(selected.origin)==[r["start"] for r in batch] and selected.t.eq(t).all()
                z = seq[:, :, t+2*FRAMES:t+3*FRAMES]
                with torch.enable_grad():
                    leaf = h.detach().requires_grad_()
                    child, _ = trace.issue(core, ctx, leaf, t+FRAMES)
                    oracle = torch.autograd.grad(child, leaf, grad_outputs=(z-child.detach())/unit,
                                                 retain_graph=True)[0]
                    online = []
                    for arm in ARMS:
                        cotangent = vectors[arm][n:n+len(batch)]
                        cotangent = cotangent.repeat_interleave(SPATIAL,3).repeat_interleave(SPATIAL,4)
                        vjp, = torch.autograd.grad(child, leaf, grad_outputs=cotangent, retain_graph=arm!=ARMS[-1])
                        online.append(vjp)
                all_directions = [torch.zeros_like(h), *online, oracle]
                shifts = [direction(projected(x), unit) for x in all_directions]
                pack = torch.cat([h+s for s in shifts]).contiguous()
                children, _ = trace.issue(core, repeat, pack, t+FRAMES)
                for mode, shift, q in zip(MODES, shifts, children.split(len(batch))):
                    mse = (q-z).square().mean(AXES)
                    a = cosine(shift, shifts[-1])
                    d = (shift/unit).square().mean(AXES).sqrt()
                    info = selected.assign(mode=mode,mse=mse.cpu().numpy(),cosine=a.cpu().numpy(),dose=d.cpu().numpy())
                    trials.append(info)
                n += len(batch)
        calls = len(quartets)*len(OFFSETS)*4*(HORIZON//FRAMES+len(PULSES)*(len(MODES)+1))
        assert n==len(keys) and trace.calls==calls
    table = pd.concat(trials)
    assert table.query('mode!="none"').dose.sub(AMPLITUDE).abs().max()<1.e-6
    return table, calls


def report(data, trials):
    metrics = [("mse","target_power"), ("wave_mse","wave_power"), ("difference_mse","difference_power")]
    results = []
    for (role, arm), rows in data.groupby(["role","arm"]):
        x = rows.groupby(["condition","file"]).mean(numeric_only=True).groupby(level=0).mean().mean()
        results.append(dict(role=role, arm=arm, cosine=x.cosine,
                            **{f"{m}_gain_pct":100*(1-x[m]/x[p]) for m,p in metrics}))
    result = pd.DataFrame(results)
    result.to_csv(R/f"{TAG}_prediction_summary.csv", index=False)
    print(result.round(6).to_string(index=False), flush=True)
    focus = trials.groupby(["condition","file","mode"]).mse.mean().unstack("mode")
    paired = []
    for arm, ref in [(m,"none") for m in MODES[1:]]+[("latent","velocity"),("latent","level")]:
        values = (-focus).assign(field_energy=focus[ref])
        paired.append(dict(candidate=arm,control=ref,**gain_difference(values,arm,ref)))
    pd.DataFrame(paired).to_csv(R/f"{TAG}_intervention_paired.csv", index=False)
    print(pd.DataFrame(paired).round(6).to_string(index=False), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()
    native = Native()
    core, digest, _ = load(native, "independent", args.seed)
    source = Episodes("dipred", "fit")
    dev = Episodes("dipred", "dev")
    source_keys, source_bank, source_budget = collect(native, source, "fit", core)
    dev_keys, dev_bank, dev_budget = collect(native, dev, "dev", core)
    pairs, held = split_source(source_keys)
    cfg = dict(seed=args.seed, core=digest, code=sha(Path(__file__)), backbone=sha(CHECKPOINT), held_re=held,
               steps=STEPS, pairs_per_batch=PAIRS_PER_BATCH, contrast_weight=CONTRAST_WEIGHT,
               pair_count=len(pairs), source=source_budget, dev=dev_budget, training_denoiser_calls=0)
    models = {arm:fit(arm, source_bank, pairs, args.seed, cfg) for arm in ARMS}
    tables = []
    for arm, model in models.items():
        source_pred = prediction_rows(model, arm, source_bank, source_keys, "fit")
        source_pred.loc[source_pred.condition.isin(held),"role"] = "held_re"
        tables.extend((source_pred, prediction_rows(model, arm, dev_bank, dev_keys, "dev")))
    all_rows = pd.concat(tables)
    replay, calls = intervene(native, core, models, dev, dev_bank, dev_keys)
    (R/f"{TAG}_{args.seed}_budget.json").write_text(json.dumps(dict(**cfg, intervention_calls=calls),indent=2)+"\n")
    all_rows.to_csv(R/f"{TAG}_prediction_files.csv.gz", index=False)
    replay.to_csv(R/f"{TAG}_intervention_files.csv.gz", index=False)
    report(all_rows, replay)
