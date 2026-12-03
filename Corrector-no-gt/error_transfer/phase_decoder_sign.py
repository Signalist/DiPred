"""Learn the odd and even finite effects of signed phase actions from one DiPred draw."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F

from flow import CHECKPOINT, Native, sha
from .conditional_window_score import BATCH
from .data import CACHE, Episodes, ROOT, groups
from .full_residual_train import atomic_save
from .local_pulse_credit import Trajectory
from .parent_innovation_denoising_score import gain_difference
from .phase_candidate_ranking import (ACTIONS, DOSE, FRAMES, METRICS, MINIBATCH, PULSES, R, READERS,
                                      TAG as PRIOR, candidates, expand, gain, inputs, keys, model_for, publish)
from .phase_child_observer import PhaseReadout

TAG = "phase_decoder_sign"
SEEDS = (42, 7)
REFERENCE_SEED = 42
STEPS = 400
LABELS = (99, 66, 33, 0)
KEYS = ["file", "condition", "origin", "t"]
ARMS = ("final", "decoder")
SIZE = 48


def velocity_channels(value):
    groups = value.unflatten(2, (4, 5)).mean(3)
    return torch.cat((value.flatten(1, 2), groups.flatten(1, 2)), dim=1)


def spatial_state(raw, decoder):
    final = raw[:, :2]
    diff = final-F.pad(final[:, :, :-1], (0, 0, 0, 0, 1, 0), mode="replicate")
    final_state = torch.cat((velocity_channels(final), velocity_channels(diff)), dim=1)
    earlier, later = decoder[-2:]
    latent = F.avg_pool2d(torch.cat((later, later-earlier), dim=1), 2)
    assert latent.shape == final_state.shape and latent.shape[1] == 2*SIZE
    return final_state, latent


@torch.inference_mode()
def collect(native, model, readers, ds, selected, archive):
    bank = {name: [] for name in (*ARMS, "x", "action", "loss")}
    metadata = []
    decoded = []
    errors = []

    def capture(_, args):
        decoded.append(args[0])

    with Trajectory(native) as trace:
        for batch in groups(selected, BATCH):
            trajectory = ds.load(batch, 200)
            prefix = trajectory[:, :, :FRAMES].contiguous()
            history = prefix
            ctx = model.prepare(prefix)
            unit = ctx[0][1]
            for t in range(0, max(PULSES)+FRAMES, FRAMES):
                if t not in PULSES:
                    history, _ = trace.issue(model, ctx, history, t)
                    continue
                decoded.clear()
                trace.stages.clear()
                hook = native.net.net.out.register_forward_pre_hook(capture)
                try:
                    raw, a, b = model.core.issue(native, ctx[0], history, t)
                finally:
                    hook.remove()
                assert tuple(trace.stages) == LABELS and len(decoded) == len(LABELS)
                base, numeric, coeff, basis = model.parts(ctx, history, raw, a, b)
                x = inputs(ctx, history, raw, base, basis)
                final, latent = spatial_state(x, decoded)
                zs, dose = candidates(readers, x, basis)
                positive = torch.stack([expand(z)*basis for z in zs[1::2]], dim=1)
                reduced = F.avg_pool3d(positive.flatten(0, 1), (1, 2, 2)).unflatten(0, positive.shape[:2])
                reference = trajectory[:, :, t+FRAMES:t+2*FRAMES]
                check = torch.stack([(publish(raw, a, b, numeric, basis, z, unit)-reference).square().mean((1,2,3,4))
                                     for z in zs], dim=1).cpu()
                labels = [(r["file"], float(r["re"]), r["start"], t) for r in batch]
                expected = archive.loc[labels, :].to_numpy().reshape(len(batch), len(METRICS), len(ACTIONS))
                result = torch.from_numpy(expected).float().transpose(1, 2).contiguous()
                torch.testing.assert_close(check, result[:, :, METRICS.index("current_full")], atol=2.e-10, rtol=1.e-6)
                errors.append((check-result[:, :, METRICS.index("current_full")]).abs().max().item())
                assert torch.allclose(dose, torch.full_like(dose, DOSE), atol=3.e-6, rtol=3.e-4)
                metadata.extend(labels)
                pair = dict(x=x.cpu(), final=final.cpu(), decoder=latent.cpu(), action=reduced.cpu(), loss=result)
                for name, value in pair.items():
                    bank[name].append(value)
                history = publish(raw, a, b, numeric, basis, coeff, unit)
        assert trace.calls == 4*len(selected)*(max(PULSES)//FRAMES+1)
    return (pd.DataFrame(metadata, columns=KEYS), {k: torch.cat(v) for k, v in bank.items()},
            trace.calls, max(errors))


class PairEffect(nn.Module):
    def __init__(self):
        super().__init__()
        self.fields = nn.Sequential(nn.Conv3d(10, 8, 3, padding=1, stride=2), nn.SiLU())
        self.state = nn.Sequential(nn.Conv2d(2*SIZE, 8, 1, stride=2), nn.SiLU())
        self.score = nn.Sequential(nn.Conv3d(18, 16, 3, padding=1), nn.SiLU(),
                                   nn.AdaptiveAvgPool3d((2,2,4)), nn.Flatten(), nn.Linear(256, 1))
        nn.init.zeros_(self.score[-1].weight)
        nn.init.zeros_(self.score[-1].bias)

    def forward(self, x, state, directions):
        state = state*state.square().mean((2, 3), keepdim=True).add(.0025).rsqrt()
        visible = self.fields(x)
        hidden = self.state(state).unsqueeze(2).expand(-1, -1, visible.shape[2], -1, -1)
        context = torch.cat((visible, hidden), dim=1)
        signed = torch.cat((torch.zeros_like(directions[:, :1]), directions, -directions), dim=1)
        z = context[:, None].expand(-1, signed.shape[1], -1, -1, -1, -1)
        change = F.avg_pool3d(signed.flatten(0, 1), 2)*10.
        value = self.score(torch.cat((z.flatten(0, 1), change), dim=1)).view(len(x), -1)
        zero, plus, minus = torch.split(value, (1, len(READERS), len(READERS)), dim=1)
        odd = .5*(plus-minus)
        even = .5*(plus+minus)-zero
        return odd, even


def targets(loss):
    outcomes = gain(loss)
    positive, negative = outcomes[:, 1::2], outcomes[:, 2::2]
    return .5*(positive-negative), .5*(positive+negative)


def build(seed):
    torch.manual_seed(seed)
    return PairEffect().cuda()


def fit(seed, arm, data, ids, cfg):
    model = build(seed)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.0014, weight_decay=1.e-5)
    rate = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, STEPS, eta_min=.00009)
    rng = np.random.default_rng(seed+841)
    odd, even = targets(data["loss"][:, :, METRICS.index("next_fit")])
    odds, evens = [], []
    curve = []
    for step in range(1, STEPS+1):
        batch = torch.as_tensor(rng.choice(ids, MINIBATCH, replace=False))
        o, e = model(*(data[k][batch].cuda() for k in ("x", arm, "action")))
        l1 = F.smooth_l1_loss(100*o, 100*odd[batch].cuda(), beta=.35)
        l2 = F.smooth_l1_loss(100*e, 100*even[batch].cuda(), beta=.35)
        optimizer.zero_grad(set_to_none=True)
        (l1+l2).backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2., error_if_nonfinite=True)
        optimizer.step()
        rate.step()
        odds.append(l1.detach())
        evens.append(l2.detach())
        if step%80 == 0:
            curve.append(dict(step=step, odd_loss=torch.stack(odds).mean().item(), even_loss=torch.stack(evens).mean().item()))
            odds.clear()
            evens.clear()
    state = dict(config=cfg, arm=arm, seed=seed, step=STEPS, model=model.state_dict(), optimizer=optimizer.state_dict(),
                 scheduler=rate.state_dict(), rng=torch.get_rng_state(), cuda_rng=torch.cuda.get_rng_state_all(),
                 numpy_rng=rng.bit_generator.state)
    atomic_save(state, ROOT/"weights"/f"{TAG}_{seed}_{arm}.pt")
    pd.DataFrame(curve).to_csv(R/f"{TAG}_{seed}_{arm}_curve.csv", index=False)
    return model.eval()


@torch.inference_mode()
def estimate(model, data, arm, peer=None):
    x, h, action = (data[name] for name in ("x", arm, "action"))
    if peer is not None:
        h = h[peer]
    output = [model(a.cuda(), b.cuda(), c.cuda()) for a, b, c in zip(x.split(MINIBATCH), h.split(MINIBATCH),
                                                                      action.split(MINIBATCH))]
    return tuple(torch.cat(values).cpu() for values in zip(*output))


def evaluate(seed, rows, data, predictions, fixed, bias, split):
    loss = data["loss"]
    fixed = fixed.loc[pd.MultiIndex.from_frame(rows[KEYS])]
    original = torch.as_tensor(fixed.map({name: i for i, name in enumerate(ACTIONS)}).to_numpy())
    head = ((original-1)//2).clamp_min(0)
    index = torch.arange(len(rows))
    odd_fit, _ = targets(loss[:, :, METRICS.index("next_fit")])
    odd_held, _ = targets(loss[:, :, METRICS.index("next_held")])

    def sign_only(odd):
        return torch.where(original>0, 1+2*head+(odd[index, head]<0).long(), 0)

    selections = dict(zero=torch.zeros_like(original), previous=original,
                      static_sign=sign_only(bias.expand_as(odd_fit)), oracle_sign=sign_only(odd_fit))
    skill = []
    for arm, (odd, even) in predictions.items():
        reconstructed = torch.stack((even+odd, even-odd), dim=2).flatten(1)
        selections[arm+"_full"] = F.pad(reconstructed, (1, 0)).argmax(1)
        selections[arm+"_sign"] = sign_only(odd)
        positive = odd>=0
        weighted = torch.where(positive, odd_held, -odd_held)
        for j, reader in enumerate(READERS):
            skill.append(rows.assign(split=split, seed=seed, arm=arm, reader=reader, prediction=odd[:,j].numpy(),
                                     target=odd_held[:,j].numpy(), gain_dot=weighted[:,j].numpy()))
    tables = []
    for arm, choices in selections.items():
        values = loss[index, choices].numpy()
        result = rows.assign(split=split, seed=seed, arm=arm, action=np.asarray(ACTIONS)[choices.numpy()])
        tables.append(result.assign(**dict(zip(METRICS, values.T))))
    scores = pd.concat(tables, ignore_index=True)
    paired = []
    for metric in ("current_full", "next_held", "next_full"):
        v = scores.groupby(["condition", "file", "arm"])[metric].mean().unstack()
        compare = [(arm, "zero") for arm in selections if arm!="zero"]
        compare.extend((("decoder_sign", "final_sign"), ("decoder_full", "final_full"), ("decoder_sign", "static_sign")))
        if "peer_sign" in selections:
            compare.extend((("decoder_sign", "peer_sign"), ("decoder_full", "peer_full")))
        for arm, control in compare:
            change = gain_difference((-v).assign(field_energy=v[control]), arm, control)
            paired.append(dict(seed=seed, split=split, metric=metric, arm=arm, control=control, **change))
    return scores, pd.DataFrame(paired), pd.concat(skill, ignore_index=True)


def prepare():
    prior = f"{PRIOR}_{REFERENCE_SEED}"
    archived = R/f"{prior}_actions.csv.gz"
    selections = R/f"{prior}_selections.csv.gz"
    manifest = json.loads((R/f"{prior}_budget.json").read_text())
    reference_paths = {arm: ROOT/"weights"/f"{prior}_{arm}.pt" for arm in READERS}
    config = dict(code=sha(Path(__file__)), native=sha(CHECKPOINT), reference=manifest["reference"],
                  actions=sha(archived), selections=sha(selections), held_re=manifest["held_re"], pulses=PULSES,
                  readers={arm: sha(path) for arm, path in reference_paths.items()}, dose=DOSE,
                  steps=STEPS, batch=MINIBATCH)
    path = CACHE/f"{TAG}_{REFERENCE_SEED}_fields.pt"
    if path.exists():
        state = torch.load(path, map_location="cpu", weights_only=False)
        if state["config"]==config:
            return state
    native = Native()
    model, meta = model_for(native, REFERENCE_SEED, "ordered", last=True)
    assert meta["sha256"]==config["reference"]
    readers = {}
    for arm, location in reference_paths.items():
        reader = PhaseReadout().cuda()
        state = torch.load(location, map_location="cpu", weights_only=False)
        assert state["arm"]==arm and state["step"]==STEPS
        reader.load_state_dict(state["model"])
        readers[arm] = reader.eval()
    actions = pd.read_csv(archived)
    assembled = dict(config=config, budget={})
    for role in ("fit", "dev"):
        ds = Episodes("dipred", role)
        items = keys(ds, role, REFERENCE_SEED)
        selected = items[1::2] if role=="fit" else items
        label = actions[actions.split.eq("dev") if role=="dev" else ~actions.split.eq("dev")]
        archive = label.set_index([*KEYS, "action"])[list(METRICS)].unstack("action").reindex(
            columns=pd.MultiIndex.from_product((METRICS, ACTIONS))).sort_index()
        rows, data, calls, difference = collect(native, model, readers, ds, selected, archive)
        assembled[role] = (rows, data)
        assembled["budget"][role] = dict(cases=len(selected), sample_denoiser_calls=calls, reproduced_action_mse=difference)
    fixed = pd.read_csv(selections).query('selection=="rank_next"').set_index(KEYS).action
    assembled["fixed"] = fixed
    atomic_save(assembled, path)
    return assembled


def run(seeds):
    all_data = prepare()
    source, features = all_data["fit"]
    dev, development = all_data["dev"]
    config = all_data["config"]
    cutoff = ~source.condition.isin(config["held_re"])
    ids = np.flatnonzero(cutoff)
    withheld = np.flatnonzero(~cutoff)
    for i, group in dev.groupby(["file", "t"]):
        assert len(group)==2 and len(group.origin.unique())==2, i
    peer = dev.groupby(["file", "t"]).origin.transform(lambda x: x.iloc[::-1].to_numpy())
    mapping = pd.MultiIndex.from_frame(dev[KEYS])
    permutation = mapping.get_indexer(pd.MultiIndex.from_frame(dev.assign(origin=peer)[KEYS]))
    assert (permutation>=0).all() and np.all(permutation!=np.arange(len(dev)))
    bias = targets(features["loss"][ids, :, METRICS.index("next_fit")])[0].mean(0)
    specifications = []
    sample = [("fit", source.iloc[ids], {k: v[ids] for k, v in features.items()}),
              ("held_re", source.iloc[withheld], {k: v[withheld] for k, v in features.items()}),
              ("dev", dev, development)]
    for seed in seeds:
        models = {arm: fit(seed, arm, features, ids, config) for arm in ARMS}
        for split, rows, data in sample:
            predictions = {arm: estimate(model, data, arm) for arm, model in models.items()}
            if split=="dev":
                predictions["peer"] = estimate(models["decoder"], data, "decoder", permutation)
            specifications.append(evaluate(seed, rows, data, predictions, all_data["fixed"], bias, split))
    for name, frames in zip(("selections", "paired", "skills"), zip(*specifications)):
        output = pd.concat(frames, ignore_index=True)
        suffix = "csv" if name=="paired" else "csv.gz"
        output.to_csv(R/f"{TAG}_{name}.{suffix}", index=False)
        if name=="paired":
            print(output.query('metric=="next_held" and arm in ["decoder_sign", "decoder_full"]')
                  .round(6).to_string(index=False), flush=True)
    metadata = dict(config=config, seeds=seeds, parameters=sum(p.numel() for p in PairEffect().parameters()),
                    **all_data["budget"])
    (R/f"{TAG}_budget.json").write_text(json.dumps(metadata, indent=2)+"\n")


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    run(parser.parse_args().seeds)
