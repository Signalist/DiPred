"""Fit a matched family of causal paired-error heads on previously issued Native windows."""

import argparse
import inspect
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch
from torch import nn

from acquire_poitiers import sha_file, write
from band_state import ARMS, BandState, arm_inputs, match_norm, offset_after, support_pairs
from data_band import MatchedWindows
from episode_data import Support
from fit_horizon_state import save_receipt, verify
from fit_measured_scope import with_columns
from fit_medium_transfer import ROOT as PREVIOUS, records
from local_context_operator import SCALE
from medium_matching import ordered_draws
from ridge_data import FOLDS
from run_innovations import read_json
from score_external import GZIP

ROOT = Path(__file__).resolve().parent
STEPS = (480,960)
VALIDATION = (160,320,480,640,800,960)
LEARNING_RATE = .00065


@torch.no_grad()
def build(panel, helper, cutoff, seed):
    _, drive, local, _, _, rate = panel.features()
    x = panel.data["x"]
    inputs = {}
    checks = []
    for name, aperture in (("common",cutoff),("whole",None)):
        pairs = [support_pairs(xx,rr,helper,aperture) for xx,rr in zip(x.split(24),rate.split(24))]
        context, before, after, m0, m1 = packet = tuple(torch.cat(v) for v in zip(*pairs))
        if name == "common":
            offset = torch.randint(1, 3, (len(x),), generator=torch.Generator().manual_seed(seed)).to(rate.device)
            shuffled = offset_after(after, offset)
            torch.testing.assert_close(
                after.unflatten(2, (3,2)).sort(dim=2).values, shuffled.unflatten(2,(3,2)).sort(dim=2).values,
                rtol=0, atol=0,
            )
            for signed, motion in ((before,m0),(after,m1)):
                a = signed.square().sum(1)
                b = match_norm(motion,signed).square().sum(1)
                nonzero = motion.norm(dim=1).gt(1e-10)
                torch.testing.assert_close(a[nonzero], b[nonzero], rtol=3e-6, atol=1e-8)
                checks.append(dict(scope=panel.scope, samples=len(x), nonzero_motion=int(nonzero.sum()),
                                   cells=nonzero.numel(), norm_energy_deficit=float((a.sum()-b.sum())/a.sum())))
        selected = ARMS[:3] if name == "common" else ARMS[3:]
        for arm in selected:
            use = offset if arm == "band_mismatched" else None
            inputs[arm] = (drive, local, *arm_inputs(packet, arm, use))
    return inputs, checks


@torch.inference_mode()
def predict(model, inputs, erase=False):
    return torch.cat([model(*x, erase=erase)[0].cpu() for x in zip(*(v.split(8) for v in inputs))])


@torch.inference_mode()
def latency(model, inputs):
    case = tuple(v[:1] for v in inputs)
    for _ in range(6):
        model(*case)
    torch.cuda.synchronize()
    start = perf_counter()
    for _ in range(60):
        model(*case)
    torch.cuda.synchronize()
    return 1000*(perf_counter()-start)/60


def load(path, step):
    old = read_json(path/"receipt.json")
    f = path/f"step{step}.pt"
    assert sha_file(f) == old["products"][f.name]
    net = BandState().cuda().eval()
    net.load_state_dict(torch.load(f, map_location="cpu", weights_only=True))
    return net


def train(path, inp, base, y, order, arm, seed, definition, cases=(), smoke=False):
    if not smoke and (path/"receipt.json").exists():
        prior = verify(path)
        assert prior["definition"] == definition and read_json(path/"order.json") == order
        return
    torch.manual_seed(seed)
    net = BandState().cuda()
    optimizer = torch.optim.AdamW(net.parameters(), lr=LEARNING_RATE, weight_decay=.001)
    start = perf_counter()
    trace, valid = [], []
    for step, ids in enumerate(order,1):
        delta, state, contribution = net(*(v[ids] for v in inp))
        prediction = base[ids]+delta
        risk = (prediction-y[ids]).square()
        optimizer.zero_grad(set_to_none=True)
        (risk.mean()/SCALE**2).backward()
        gradient = nn.utils.clip_grad_norm_(net.parameters(),.8)
        key_grad = net.key[0].weight.grad.norm()
        value_grad = net.value[0].weight.grad.norm()
        query_grad = net.query_key.weight.grad.norm()
        state_grad = net.decode[-1].weight.grad.norm()
        if step == 1:
            assert torch.equal(prediction,base[ids]) and state.var()>0 and state_grad>0
        if step == 2:
            assert key_grad>0 and value_grad>0 and query_grad>0
        if step in (2,160,480,960):
            assert torch.equal(prediction[:,:,0],base[ids,:,0])
        optimizer.step()
        scalars = (risk.mean(),risk[:,:,0].mean(),risk[:,:,:5].mean(),risk[:,:,-5:].mean(),
                   delta.square().mean(),contribution.square().mean(),state.var(),gradient,key_grad,value_grad,
                   query_grad,state_grad)
        trace.append([step,*torch.stack(scalars).detach().cpu().tolist()])
        if not smoke and step in STEPS:
            torch.save(net.state_dict(),path/f"step{step}.pt")
        if not smoke and step in VALIDATION:
            net.eval()
            for target, features in cases:
                error = (target.data["y"].cpu()-target.base().cpu()-predict(net,features[arm])).square()
                mse = error.mean(dim=(1,3,4))
                ids = target.data["rows"].file.to_numpy()
                score = pd.DataFrame(mse.numpy()).groupby(ids).mean().mean().to_numpy()
                valid.append(dict(step=step,scope=target.scope,mse=score.mean(),first=score[0],
                                  early5=score[:5].mean(),late5=score[-5:].mean()))
            net.train()
    assert np.isfinite(trace).all()
    if smoke:
        return
    cols = ["step","mse","first","early5","late5","correction_energy","state_output_energy",
            "state_variance","gradient","key_gradient","value_gradient","query_gradient","readout_gradient"]
    pd.DataFrame(trace,columns=cols).to_csv(path/"train.csv",index=False)
    pd.DataFrame(valid).to_csv(path/"validation.csv",index=False)
    write(path/"order.json",order)
    save_receipt(path,"receipt.json",arm=arm,definition=definition,updates=len(order),
                 batch_windows=len(order[0]),parameters=sum(p.numel() for p in net.parameters()),
                 fit_and_validation_wall_s=perf_counter()-start)


def run(seed, arms, smoke):
    data = MatchedWindows()
    helper = Support()
    helper_path = Path(inspect.getfile(Support))
    out = ROOT/"fits"/str(seed)
    definition = dict(code={n:sha_file(ROOT/n) for n in ("fit_band_state.py","band_state.py",
                        "band_geometry.py","data_band.py","PROTOCOL.md")}, source=data.provenance,
                      anchor=sha_file(PREVIOUS/"fits/42/receipt.json"),
                      support=sha_file(helper_path), support_weights=sha_file(helper_path.parent.parent/"history_state/history.pt"),
                      seed=seed, arms=list(arms), checkpoints=list(STEPS), validation=list(VALIDATION),
                      optimizer=dict(name="AdamW",lr=LEARNING_RATE,weight_decay=.001,gradient_clip=.8),
                      analysis="historical development tracks")
    if not smoke:
        out.mkdir(exist_ok=True,parents=True)
        if not (out/"definition.json").exists():
            write(out/"definition.json",definition)
        assert read_json(out/"definition.json") == definition
    rows, registry, thresholds, controls, timings, fits = [], [], [], [], [], {}
    for fold, _ in enumerate(FOLDS):
        a,b,targets,matches,table,cutoff,_,levels,_ = data.fold(fold)
        roster_size = len(a.data["rows"])
        order = ordered_draws(matches,roster_size,STEPS[-1],seed+fold)["mixed"]
        if seed == 42:
            previous = PREVIOUS/f"fits/42/mixed/{fold}/recurrent_seed/order.json"
            assert read_json(previous) == order
        registry.append(table)
        thresholds.append(levels)
        packs = [build(p,helper,cutoff,seed+19*fold+j) for j,p in enumerate((a,b))]
        inputs = {k:tuple(torch.cat((u,v)) for u,v in zip(packs[0][0][k],packs[1][0][k])) for k in arms}
        base, y = (torch.cat((get(a),get(b))) for get in (lambda p:p.base(),lambda p:p.data["y"]))
        if smoke:
            for arm in arms:
                train(out,inputs[arm],base,y,order[:5],arm,seed,None,smoke=True)
                print("real-flow zero addition and state gradient verified",fold,arm,flush=True)
            return
        controls.extend(dict(fold=fold,**v) for _,checks in packs for v in checks)
        cases = []
        for j, panel in enumerate(targets):
            inp, checks = build(panel,helper,cutoff,seed+19*fold+j+2)
            cases.append((panel,inp))
            controls.extend(dict(fold=fold,**v) for v in checks)
        for arm in arms:
            key = f"{fold}/{arm}"
            path = out/key
            path.mkdir(exist_ok=True,parents=True)
            train(path,inputs[arm],base,y,order,arm,seed,sha_file(out/"definition.json"),cases)
            fits[key] = sha_file(path/"receipt.json")
            for step in STEPS:
                model = load(path,step)
                for target, inp in cases:
                    origin = target.base().cpu()
                    d = predict(model,inp[arm])
                    assert not d[:,:,0].any()
                    records(rows,target,fold,arm,step,seed,origin+d)
                    if arm == "band_ordered":
                        records(rows,target,fold,arm+"_erased",step,seed,origin+predict(model,inp[arm],erase=True))
                if step == STEPS[-1]:
                    timings.append(dict(fold=fold,arm=arm,gpu=str(torch.cuda.get_device_name()),
                                        head_latency_ms=latency(model,cases[0][1][arm]),
                                        training_originals_measured=table.measured_file.nunique(),
                                        training_originals_numerical=table.numerical_file.nunique(),
                                        training_windows=len(set(v for batch in order for v in batch))))
            print("completed matched support state",seed,fold,arm,flush=True)
    raw = with_columns(pd.DataFrame(rows))
    key = ["scope","file","rate","boundary","arm","checkpoint","seed"]
    assert not raw.duplicated(key+["lead"]).any() and raw.groupby(key).lead.nunique().eq(20).all()
    raw.to_csv(out/"physical_leads.csv.gz",index=False,compression=GZIP)
    pd.concat(registry,ignore_index=True).to_csv(out/"source_matches.csv",index=False)
    pd.concat(thresholds,ignore_index=True).to_csv(out/"source_thresholds.csv",index=False)
    pd.DataFrame(controls).to_csv(out/"control_parity.csv",index=False)
    pd.DataFrame(timings).to_csv(out/"cost.csv",index=False)
    save_receipt(out,"receipt.json",definition=sha_file(out/"definition.json"),fits=fits,
                 updates=len(fits)*STEPS[-1],cached_forecast_rule="one original Native trajectory, four original denoises",
                 future_labels="complete physical MSE; unchanged legal first frame", new_denoises=0,new_confirmation_opened=0)


if __name__ == "__main__":
    options = argparse.ArgumentParser(description=__doc__)
    options.add_argument("--seed",type=int,choices=(42,7,109),default=42)
    options.add_argument("--arms",nargs="+",choices=ARMS,default=ARMS)
    options.add_argument("--smoke",action="store_true")
    args = options.parse_args()
    run(args.seed,args.arms,args.smoke)
