"""Predict the signed parent-error directions most associated with later residual changes."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
import torch.nn.functional as F

from flow import sha
from .data import ROOT
from .full_residual_train import atomic_save
from .parent_direction_features import path as features_path
from .parent_innovation_denoising import Data, SEEDS, features, net
from .simple_res_dynamics import SCALE

TAG = "parent_direction_readout"
NORMALIZED = "parent_direction_normalized"
ARMS = ("paired_decoder", "current_decoder", "final_fields", "implicit", "measured", "measured_energy")
RANK = 6
WIDTH = 28
BATCH = 24
STEPS = 400
R = ROOT / "results"


def weighted_center(x, weights):
    return x-(weights[:, None]*x).sum(0)


def subspaces(parent, future, weights, rank):
    """Select measured-error directions from source cross-covariance or source error energy."""
    e = weighted_center(parent.flatten(1).double(), weights)
    f = future-future.mean(2, keepdim=True)
    y = weighted_center(f.flatten(1).double(), weights)
    weighted_e = weights[:, None]*e
    cross = weighted_e.T @ y
    task = torch.linalg.eigh(cross @ cross.T).eigenvectors[:, -rank:].flip(1)
    energy = torch.linalg.eigh(weighted_e.T @ e).eigenvectors[:, -rank:].flip(1)
    return task.float().contiguous(), energy.float().contiguous()


def prefix_units(data, normalized):
    initial = data["initial"]
    shape = (len(initial),1,1,1,1)
    if not normalized:
        return data, initial.new_ones(shape)
    mean = initial.mean(2,keepdim=True)
    scale = (initial-mean).square().mean((1,2,3,4),keepdim=True).clamp_min((.005/SCALE)**2).sqrt()
    updates = {k:(data[k]-mean)/scale for k in ("initial","parent","native")}
    updates.update({k:data[k]/scale for k in ("repair","target")})
    updates["target_state"] = data["target_state"]/scale.squeeze(2)
    return dict(data,**updates), scale


class EpisodesWithDecoder(Data):
    def __init__(self, seed, role, normalized):
        super().__init__(seed, role)
        p = features_path(seed, role)
        saved = torch.load(p, map_location="cpu")
        assert saved["config"]["history_cache"] == self.digest
        assert saved["config"]["parent"] == self.config["parent"]
        self.feature_sha = sha(p)
        self.values["decoder"] = saved["feature"].cuda()
        self.values["previous_decoder"] = saved["previous"].cuda()
        self.values, scale = prefix_units(self.values, normalized)
        self.values["physical_factor"] = scale.reshape(-1).square()
        bins = self.rows.groupby(["file", "t"]).indices
        partners = np.arange(len(self.rows))
        for ids in bins.values():
            i = ids[np.argsort(self.rows.origin.to_numpy()[ids])]
            partners[i] = np.roll(i, 1)
        assert np.all(self.rows.origin.to_numpy()[partners] != self.rows.origin.to_numpy())
        self.peer = torch.as_tensor(partners, device="cuda")


def spread_fields(x, reference):
    z = x.flatten(1, 2)
    anchor = reference.flatten(1, 2)
    difference = torch.diff(x, dim=2, prepend=x[:, :, :1]).flatten(1, 2)
    local = z-F.avg_pool2d(z, 3, stride=1, padding=1, count_include_pad=False)
    fields = torch.cat((z, z-anchor, difference, z.abs(), local, (z*anchor).tanh()), dim=1)
    return fields*fields.square().mean((2,3),keepdim=True).clamp_min(1.).rsqrt()


class DirectionReadout(nn.Module):
    def __init__(self, basis, state_shape):
        super().__init__()
        self.register_buffer("basis", basis)
        self.state_shape = state_shape
        self.compress = nn.Sequential(nn.Conv2d(106, WIDTH, 1), nn.SiLU(),
                                      nn.Conv2d(WIDTH, WIDTH, 3, padding=1), nn.SiLU(),
                                      nn.Conv2d(WIDTH, 2, 1))
        self.predict = net(26, 8, WIDTH)
        nn.init.zeros_(self.compress[-1].weight)
        nn.init.zeros_(self.compress[-1].bias)

    def coordinates(self, d, arm, condition, increment, partner=None):
        if arm == "final_fields":
            past = spread_fields(d["parent"], d["initial"])
            current = spread_fields(d["native"], d["parent"])
        else:
            current = d["decoder"].float()
            past = d["previous_decoder"].float() if partner is None else partner.float()
            if arm == "current_decoder":
                past = current-F.avg_pool2d(current, 3, stride=1, padding=1, count_include_pad=False)
        # The shared condition and legal published increment are available in every arm.
        x = self.compress(torch.cat((past, current, condition, increment), dim=1))
        return x.flatten(1) @ self.basis

    def future(self, fields, state):
        grid = (state @ self.basis.T).reshape(-1,*self.state_shape)
        return self.predict(torch.cat((fields, grid), dim=1)).unflatten(1, (2,4))


@torch.inference_mode()
def evaluate(model, data, arm, actions):
    result = []
    frame_dims = (1,2,3,4)
    for ids in torch.arange(len(data.rows), device="cuda").split(96):
        d = data.batch(ids)
        condition, fields, increment = features(d)
        state = model.coordinates(d, arm, condition, increment)
        target = d["target_state"].flatten(1) @ model.basis
        if arm.startswith("measured"):
            state = target
        factor = d["physical_factor"]
        energy = target.square().mean(1)*factor
        power = state.square().mean(1)*factor
        dot = (state*target).mean(1)*factor
        for action in actions:
            if action == "zero":
                used = torch.zeros_like(state)
            elif action == "flip":
                used = -state
            elif action == "wrong_parent":
                partner = data.values["previous_decoder"][data.peer[ids]]
                used = model.coordinates(d, arm, condition, increment, partner)
            elif action == "wrong_measured":
                other = data.values["target_state"][data.peer[ids]]
                used = other.flatten(1) @ model.basis
            else:
                used = state
            prediction = model.future(fields, used)
            y = d["target"]
            wave = prediction-prediction.mean(2, keepdim=True)
            field_gain = (2*prediction*y-prediction.square()).mean(frame_dims)*factor*SCALE**2
            wave_gain = (2*wave*y-wave.square()).mean(frame_dims)*factor*SCALE**2
            stats = torch.stack((d["field_energy"], field_gain, d["wave_energy"], wave_gain,
                                 energy, power, dot), 1).cpu().numpy()
            tab = pd.DataFrame(stats, columns=["field_energy","field_gain","wave_energy","wave_gain",
                                                "state_energy","state_power","state_dot"])
            result.append(pd.concat((data.rows.iloc[ids.cpu().tolist()].reset_index(drop=True), tab), axis=1)
                          .assign(action=action))
    return pd.concat(result, ignore_index=True)


def averages(table):
    numeric = ["field_energy","field_gain","wave_energy","wave_gain","state_energy","state_power","state_dot"]
    return table.groupby(["condition","file"])[numeric].mean().groupby(level=0).mean()


def metrics(row):
    denominator = np.sqrt(row.state_energy*row.state_power)
    return dict(field_gain_pct=100*row.field_gain/row.field_energy, wave_gain_pct=100*row.wave_gain/row.wave_energy,
                state_gain_pct=100*(2*row.state_dot-row.state_power)/row.state_energy,
                state_cosine=row.state_dot/denominator if denominator>0 else 0.)


def paths(seed, arm, tag=TAG):
    return ROOT/"weights"/f"{tag}_{seed}_{arm}.pt"


def train(fit, dev, seed, arm, basis, state_shape, mass, tag):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed+1402)
    model = DirectionReadout(basis, state_shape).cuda()
    rms = ((fit.values["target_state"].flatten(1) @ basis).square() * mass.float()[:,None]).sum(0).sqrt()
    rms = rms.clamp_min(.02)
    cfg = dict(seed=seed, arm=arm, rank=RANK, width=WIDTH, steps=STEPS, batch=BATCH, source=fit.digest,
               dev=dev.digest, source_decoder=fit.feature_sha, dev_decoder=dev.feature_sha, code=sha(Path(__file__)),
               params=sum(v.numel() for v in model.parameters()), prefix_units=tag==NORMALIZED)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=.0001)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, STEPS, eta_min=.00005)
    curve = []
    losses = []
    probability = mass.cpu().numpy()
    for step in range(1, STEPS+1):
        idx = torch.as_tensor(rng.choice(len(fit.rows), BATCH, p=probability), device="cuda")
        d = fit.batch(idx)
        condition, fields, increment = features(d)
        s = model.coordinates(d, arm, condition, increment)
        target = d["target_state"].flatten(1) @ basis
        use = target if arm.startswith("measured") else s
        predict = model.future(fields, use)
        loss = (predict-d["target"]).square().mean()
        state_loss = ((s-target)/rms).square().mean()
        weight = 0. if arm in ("implicit", "measured", "measured_energy") else .25
        optimizer.zero_grad(set_to_none=True)
        (loss+weight*state_loss).backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2., error_if_nonfinite=True)
        optimizer.step()
        scheduler.step()
        losses.append((loss.item(),state_loss.item()))
        if step % 100 == 0:
            model.eval()
            stats = metrics(averages(evaluate(model, dev, arm, ("normal",))).mean())
            model.train()
            a,b = np.mean(losses,axis=0)
            val = dict(seed=seed,arm=arm,step=step,source_field_loss=a,source_state_loss=b,**stats)
            curve.append(val)
            print(val,flush=True)
            losses.clear()
    checkpoint = paths(seed,arm,tag)
    atomic_save(dict(config=cfg,step=STEPS,model=model.state_dict(),optimizer=optimizer.state_dict(),
                     scheduler=scheduler.state_dict(),rng=rng.bit_generator.state,torch_rng=torch.get_rng_state(),
                     cuda_rng=torch.cuda.get_rng_state_all(),curve=curve), checkpoint)
    return model.eval(), sha(checkpoint), curve


def summarize(rows,tag):
    results = []
    for (seed, role, arm, action), table in rows.groupby(["seed","role","arm","action"]):
        for lo,hi in ((21,40),(21,200),(161,200)):
            subset = table[(table.t>=lo-1)&(table.t<hi)]
            v = averages(subset)
            for condition, stat in [("equal_Re",v.mean()),*v.iterrows()]:
                results.append(dict(seed=seed,role=role,arm=arm,action=action,lo=lo,hi=hi,
                                    condition=condition,**metrics(stat)))
    f = pd.DataFrame(results)
    f.to_csv(R/f"{tag}_summary.csv",index=False)
    print(f.query('role=="dev" and lo==21 and hi==200 and condition=="equal_Re"').round(5).to_string(index=False),
          flush=True)


def run(seeds, normalized):
    tag = NORMALIZED if normalized else TAG
    all_rows,curve = [],[]
    for seed in seeds:
        source,dev = [EpisodesWithDecoder(seed,role,normalized) for role in ("fit","dev")]
        assert set(source.rows.file).isdisjoint(dev.rows.file)
        assert source.config["parent"]==dev.config["parent"]
        block = source.values["target_state"]
        prob = source.mass.to_numpy()
        mass = torch.as_tensor(prob/prob.sum(), device="cuda")
        task,energy = subspaces(block,source.values["target"],mass,RANK)
        for arm in ARMS:
            basis = energy if arm=="measured_energy" else task
            model,digest,logs = train(source,dev,seed,arm,basis,block.shape[1:],mass,tag)
            curve.extend(logs)
            for data in (source,dev):
                actions = ["normal","zero","flip"]
                if arm in ("paired_decoder","implicit"):
                    actions.append("wrong_parent")
                if arm.startswith("measured"):
                    actions.append("wrong_measured")
                table = evaluate(model,data,arm,actions)
                all_rows.append(table.assign(seed=seed,role=data.config["role"],arm=arm,weight_sha256=digest))
    rows = pd.concat(all_rows,ignore_index=True)
    rows.to_csv(R/f"{tag}_files.csv.gz",index=False)
    pd.DataFrame(curve).to_csv(R/f"{tag}_curve.csv",index=False)
    summarize(rows,tag)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seeds",type=int,nargs="+",default=SEEDS)
    p.add_argument("--normalized",action="store_true",help="Center velocity and scale by the observed prefix variation.")
    args = p.parse_args()
    run(args.seeds,args.normalized)
