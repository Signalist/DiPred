"""Fit local query-relative directions with separately matched support orientation."""

import os
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch
from torch import nn

from clock_support import common_history, prepare
from differential_data import Support
from fit_dynamic import setup
from fit_phase import GZIP, save, trusted
from innovation_assay import long_rows, measures
from local_corrector import assemble, expand, pool
from reference_data import ids_allowed, measured
from score_innovation_assay import files
from score_phase_tangents import boot, gain
from stage_refinement_fields import filestamp
from strong_measured import OOF, joined, packet
import train_coverage as prior
import train_local_reference


HERE = Path(__file__).resolve().parent
OUT = HERE / "fit"
STEPS = (128, 384)
ARMS = ("support_energy", "observed_orientation", "shifted_orientation", "signed_orientation")
SEED = 42


def direction(x, dim):
    return x / x.square().sum(dim, keepdim=True).sqrt().clamp_min(1e-7)


@torch.no_grad()
def lawful_features(p, helper):
    x, b, h, a = [v.cuda() for v in (p.obs, p.native, p.history, p.anchor)]
    rate = torch.as_tensor(p.meta.rate.to_numpy(), device=x.device)
    signed, motion = prepare(x, rate, helper)
    query = assemble(x, b, h, a, rate, (common_history(x, rate), torch.zeros_like(signed)))
    coords = pool(b - a)
    axis = direction(coords, 1)
    delta = coords.square().sum(1, keepdim=True).sqrt() / np.sqrt(2)
    perp = torch.stack((-axis[:, 1], axis[:, 0]), dim=1)
    scale = query["scale"]
    signed = pool(signed).unflatten(1, (4, 2))
    motion = pool(motion).unflatten(1, (4, 2))
    energy = signed.square().sum(2).sqrt() / scale
    amplitude = torch.log1p(energy).expand(-1, -1, a.shape[2], -1, -1)
    forward, across = ((q[:, None]) for q in (axis, perp))
    orientations = [torch.zeros_like(signed), motion, signed.roll((1, 4), dims=(-2, -1)), signed]
    features = {}
    for arm, raw in zip(ARMS, orientations):
        oriented = direction(raw, 2)
        dot = (oriented * forward).sum(2)
        cross = (oriented * across).sum(2)
        if arm != "support_energy":
            active = oriented.square().sum(2).gt(0.99)
            if active.any():
                axis_exists = axis.square().sum(1, keepdim=True).gt(.99)
                support = (active & axis_exists).expand_as(dot)
                torch.testing.assert_close((dot.square()+cross.square())[support],
                                           torch.ones_like(dot[support]), atol=5e-6, rtol=0)
        features[arm] = torch.cat((query["query"], amplitude, dot, cross), dim=1)
    return dict(features=features, anchor=a, axis=axis, perp=perp, scale=scale, action=delta)


class DirectionalProbe(nn.Module):
    def __init__(self):
        super().__init__()
        self.encode = nn.Sequential(nn.Conv3d(28, 14, 3, padding=1), nn.SiLU(),
                                    nn.Conv3d(14, 14, 3, padding=1), nn.SiLU())
        self.decode = nn.Conv3d(14, 2, 1)
        nn.init.zeros_(self.decode.weight)
        nn.init.zeros_(self.decode.bias)

    def forward(self, features, anchor, axis, perp, scale, action):
        w = self.decode(self.encode(features))
        offset = (w[:, :1]*axis+w[:, 1:]*perp)*action
        return anchor + expand(offset)


def subset(info, arm, ix):
    return dict(features=info["features"][arm][ix], **{k:v[ix] for k,v in info.items() if k!="features"})


@torch.no_grad()
def issue(model, f, arm):
    return torch.cat([model(**subset(f, arm, slice(q,q+12))).cpu()
                      for q in range(0, len(f["anchor"]), 12)])


def train(train_data, held_data, target, arm, draws, folder):
    torch.manual_seed(SEED)
    model = DirectionalProbe().cuda()
    optim = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=.002)
    test = subset(train_data, arm, slice(0, 4))
    assert torch.equal(model(**test), test["anchor"])
    loss_scale = float((train_data["anchor"]-target).square().mean())
    folder.mkdir(parents=True, exist_ok=True)
    issued, training = {}, []
    start = perf_counter()
    for step, row in enumerate(draws, 1):
        ix = torch.as_tensor(row, device="cuda")
        opt = subset(train_data, arm, ix)
        forecast = model(**opt)
        e = (forecast-target[ix]).square().mean((1,3,4))
        loss = e.mean()
        optim.zero_grad(set_to_none=True)
        (loss/loss_scale).backward()
        grad = [prior.gradient(c).item() for c in (model.encode,model.decode)]
        if step == 2:
            assert min(grad)>0
        training.append([step, loss.item(), e[:,0].mean().item(), e[:,:5].mean().item(),
                         e[:,-5:].mean().item(), (forecast-opt["anchor"]).square().mean().item(), *grad])
        optim.step()
        if step in STEPS:
            torch.save(model.state_dict(), folder/f"step{step}.pt")
            issued[step] = issue(model, held_data, arm)
    cols = ["step","mse","first","early5","late5","energy","encoder_grad","decoder_grad"]
    pd.DataFrame(training, columns=cols).to_csv(folder/"train.csv", index=False)
    save(folder, seed=SEED, seconds=perf_counter()-start, updates=len(draws),
         parameters=sum(p.numel() for p in model.parameters()), new_native_denoises=0)
    return issued


@torch.no_grad()
def previous_direct(foldid, held, helper):
    directory = HERE.parent / "local_reference_utility" / "strong_measured" / str(foldid) / "direct_raw"
    features = train_local_reference.features(held, helper)
    features["backtest"].zero_()
    from local_corrector import LocalCorrector
    m = LocalCorrector("parallel_direct").cuda()
    outputs = {}
    for step in STEPS:
        trusted(directory, f"step{step}.pt")
        m.load_state_dict(torch.load(directory/f"step{step}.pt", map_location="cpu", weights_only=True))
        outputs[step] = m(**features).cpu()
    return outputs


def run():
    setup()
    torch.set_num_threads(4)
    proof = trusted(OOF, "nested_groups.csv")
    cache = Path(os.environ.get("DIPRED_CONTROLLED_TRANSFER_CACHE", "/tmp/dipred-controlled-transfer-v1"))
    origin = cache / proof["pack"]
    assert filestamp(origin)==proof["pack_sha256"] and proof["no_stored_future_targets"]
    z = torch.load(origin, map_location="cpu", weights_only=True)
    dataset = measured()
    whole = joined(dataset)
    helper = Support()
    outputs = []
    for j, fold in enumerate(z["folds"]):
        fit = packet(fold["source"], fold["source_issue"], whole)
        held = packet(fold["outer"], fold["outer_issue"], dataset[fold["scope"]])
        legal, removal = ids_allowed(fit, held)
        assert len(legal)==len(fit.obs)
        f, v = lawful_features(fit, helper), lawful_features(held, helper)
        ledger = prior.draws(fit.meta, SEED, STEPS[-1])
        folder = OUT/str(j)
        arms = {arm:train(f,v,fit.target.cuda(),arm,ledger,folder/arm) for arm in ARMS}
        comparator = previous_direct(j, held, helper)
        pd.DataFrame(ledger).to_csv(folder/"draws.csv", index=False, header=False)
        mask = torch.ones_like(held.target[:, :1])
        rows = []
        for step in STEPS:
            components = {**held.references,"frozen_direct":held.anchor,"unrestricted":comparator[step],
                          **{arm:p[step] for arm,p in arms.items()}}
            for arm, pred in components.items():
                item = measures(held.target,pred,mask,held.anchor,pred-held.anchor)
                rows.append(long_rows(held.meta,SEED,fold["scope"],arm,item).assign(checkpoint=step))
        raw = pd.concat(rows,ignore_index=True)
        raw.to_csv(folder/"leads.csv.gz", index=False, compression=GZIP)
        save(folder, fold=j, scope=fold["scope"], excluded=removal, fit_windows=len(fit.obs), held_windows=len(held.obs))
        outputs.append(raw)
        print("Finished fold",j,fold["scope"],flush=True)
    raw = pd.concat(outputs,ignore_index=True)
    raw.to_csv(OUT/"leads.csv.gz",index=False,compression=GZIP)
    raw["first"] = raw.mse.where(raw.lead.eq(1))
    raw["early5"] = raw.mse.where(raw.lead.le(5))
    raw["late5"] = raw.mse.where(raw.lead.ge(16))
    results = []
    metrics = ["mse","first","early5","late5","dynamic","mean_field","lag1","lag4"]
    for (scope,step),df in raw.groupby(["scope","checkpoint"]):
        f = files(df,["arm"],metrics)
        for metric in metrics:
            m = f[metric].unstack("arm")
            for ref in (*ARMS[:-1],"frozen_direct","unrestricted","native","simple_refit","ordinary_ridge","measured_mean"):
                if ref in m:
                    v = m[["signed_orientation", ref]]
                    results.append(dict(scope=scope,step=step,metric=metric,reference=ref,**boot(v,gain)))
    table = pd.DataFrame(results)
    table.to_csv(OUT/"paired.csv",index=False)
    save(OUT, code=filestamp(__file__), protocol=filestamp(HERE/"PROTOCOL.md"),
         data=proof["pack_sha256"], seed=SEED, updates=len(ARMS)*len(z["folds"])*STEPS[-1],
         new_native_denoises=0,new_confirmation_opened=0)
    print(table.query('step==384 and metric=="mse"')[["scope","reference","effect_pct","file_lo","file_hi"]].to_string(index=False))


if __name__=="__main__":
    run()
