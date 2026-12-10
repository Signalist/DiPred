"""Train and score neural corrections whose output lives in the spatial remainder band."""

import argparse
import inspect
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch
from torch import nn

from acquire_poitiers import sha_file, write
from audit_bands import pair_terms, split
from band_geometry import lowpass
from complement_state import ARMS, ComplementState, lawful_inputs, support
from data_band import MatchedWindows
from episode_data import Support
from fit_band_state import STEPS, VALIDATION
from fit_horizon_state import save_receipt, verify
from fit_measured_scope import with_columns
from fit_medium_transfer import OUT as MATCHED, records
from initial_inputs import KEYS
from local_context_operator import SCALE
from medium_matching import ordered_draws
from regime_data import HISTORY
from ridge_data import FOLDS
from run_innovations import read_json
from score_external import GZIP

ROOT = Path(__file__).resolve().parent
ROLES = ("measured","mixed")
WIDTH = 8


@torch.no_grad()
def pack(panel, cut, helper):
    p = panel.data
    rate = torch.as_tensor(p["rows"].rate.to_numpy(),device=p["x"].device)
    fields = p["x"],p["refs"]["native"],p["refs"][HISTORY],panel.direct,rate
    batches = [lawful_inputs(*v,cut,helper) for v in zip(*(t.split(16) for t in fields))]
    return tuple(torch.cat(q) for q in zip(*batches))


@torch.inference_mode()
def predict(net, inp, arm):
    return torch.cat([net(*q,full=arm=="full_history")[0].cpu() for q in zip(*(a.split(WIDTH) for a in inp))])


def load(path, step, cutoff):
    key = f"step{step}.pt"
    assert sha_file(path/key) == read_json(path/"receipt.json")["products"][key]
    net = ComplementState(cutoff).cuda().eval()
    net.load_state_dict(torch.load(path/key,map_location="cpu",weights_only=True))
    return net


def fit(path, source, base, y, order, arm, cutoff, seed, definition, validate, smoke):
    if not smoke and (path/"receipt.json").exists():
        check = verify(path)
        assert check["definition"]==definition and read_json(path/"order.json")==order
        return
    torch.manual_seed(seed)
    model = ComplementState(cutoff).cuda()
    opt = torch.optim.AdamW(model.parameters(),lr=.00065,weight_decay=.001)
    start = perf_counter()
    track, evaluations = [], []
    for i, idx in enumerate(order,1):
        delta, state = model(*(v[idx] for v in source),full=arm=="full_history")
        point = base[idx]+delta
        loss = (point-y[idx]).square()
        opt.zero_grad(set_to_none=True)
        (loss.mean()/SCALE**2).backward()
        total = nn.utils.clip_grad_norm_(model.parameters(),.8)
        encoder = model.values[0].weight.grad.norm()
        readout = model.output[-1].weight.grad.norm()
        if i == 1:
            assert torch.equal(point,base[idx]) and readout>0 and state.var()>0
        if i == 2:
            assert encoder>0 and model.query[0].weight.grad.norm()>0
            if arm != "full_history":
                ratio = (lowpass(delta.double(),cutoff).norm()/delta.double().norm()).item()
                assert ratio < 5e-6, ratio
        if i in (2,160,480,960):
            assert torch.equal(point[:,:,0],base[idx,:,0])
        opt.step()
        track.append([i,*torch.stack((loss.mean(),loss[:,:,0].mean(),loss[:,:,:5].mean(),loss[:,:,-5:].mean(),
                                      state.var(),delta.square().mean(),total,encoder,readout)).detach().cpu().tolist()])
        if not smoke and i in STEPS:
            torch.save(model.state_dict(),path/f"step{i}.pt")
        if not smoke and i in VALIDATION:
            for panel,value in validate:
                r = panel.data["y"].cpu()-panel.base().cpu()-predict(model,value,arm)
                levels = r.square().mean(dim=(1,3,4))
                by_track = pd.DataFrame(levels.numpy()).groupby(panel.data["rows"].file.to_numpy()).mean().mean()
                evaluations.append(dict(step=i,scope=panel.scope,mse=by_track.mean(),first=by_track.iloc[0],
                                        early5=by_track.iloc[:5].mean(),late5=by_track.iloc[-5:].mean()))
    assert np.isfinite(track).all()
    if not smoke:
        pd.DataFrame(track,columns=["step","mse","first","early5","late5","state_variance",
                     "correction_energy","gradient","state_gradient","readout_gradient"]).to_csv(path/"train.csv",index=False)
        pd.DataFrame(evaluations).to_csv(path/"validation.csv",index=False)
        write(path/"order.json",order)
        save_receipt(path,"receipt.json",definition=definition,arm=arm,updates=len(order),batch_windows=WIDTH,
                     parameters=sum(p.numel() for p in model.parameters()),fit_and_validation_wall_s=perf_counter()-start)


def band_rows(rows, panel, correction, cutoff, role, arm, seed, step, f):
    r = panel.data["y"].cpu()-panel.base().cpu()
    error, delta = split(r,cutoff),split(correction,cutoff)
    identity = panel.data["rows"][KEYS].to_dict("records")
    for name,e in error.items():
        d = delta[name]
        for component in ("total","dynamic"):
            if component=="dynamic":
                e = e-e.mean(2,keepdim=True)
                d = d-d.mean(2,keepdim=True)
            results=pair_terms(e,d).tolist()
            rows.extend(dict(scope=panel.scope,fold=f,role=role,arm=arm,seed=seed,checkpoint=step,
                             band=name,component=component,**key,reference_mse=a,alignment=b,
                             energy=c,candidate_mse=g) for key,(a,b,c,g) in zip(identity,results))


def run(seed, roles, arms, smoke):
    torch.backends.cuda.matmul.allow_tf32 = False
    dataset = MatchedWindows()
    helper = Support()
    helper_path = Path(inspect.getfile(Support))
    out = ROOT/"frequency_complement"/str(seed)
    identity = dict(code={k:sha_file(ROOT/k) for k in ("fit_complement.py","complement_state.py","data_band.py",
                     "band_geometry.py","COMPLEMENT_PROTOCOL.md","audit_bands.py")},
                    source=dataset.provenance,roles=list(roles),arms=list(arms),seed=seed,steps=list(STEPS),
                    validation=list(VALIDATION),source_audit=sha_file(ROOT/"audit/receipt.json"),
                    matched=sha_file(MATCHED/"42/receipt.json"),support=sha_file(helper_path),
                    support_weights=sha_file(helper_path.parent.parent/"history_state/history.pt"),
                    optimizer=dict(name="AdamW",lr=.00065,weight_decay=.001,gradient_clip=.8,tf32_matmul=False))
    if not smoke:
        out.mkdir(exist_ok=True,parents=True)
        definition = out/"definition.json"
        if not definition.exists():
            write(definition,identity)
        assert read_json(definition)==identity
    rows, bands, fits, costs = [], [], {}, []
    for f,_ in enumerate(FOLDS):
        a,b,panels,matches,book,cutoff,*_ = dataset.fold(f)
        draws = ordered_draws(matches,len(a.data["rows"]),STEPS[-1],seed+f)
        if seed==42:
            for role in ROLES:
                assert draws[role]==read_json(MATCHED/f"42/{role}/{f}/recurrent_seed/order.json")
        bank = tuple(torch.cat((u,v)) for u,v in zip(pack(a,cutoff,helper),pack(b,cutoff,helper)))
        target_cues = [(p,pack(p,cutoff,helper)) for p in panels] if not smoke else []
        base = torch.cat((a.base(),b.base()))
        truth = torch.cat((a.data["y"],b.data["y"]))
        for arm in arms:
            source = support(bank,arm)
            held = [(p,support(t,arm)) for p,t in target_cues]
            for role in roles:
                order = draws[role]
                if smoke:
                    fit(out,source,base,truth,order[:5],arm,cutoff,seed,None,held,True)
                    print("real-flow fine-grid projection and state gradient",f,role,arm,flush=True)
                    continue
                k = f"{f}/{role}/{arm}"
                path = out/k
                path.mkdir(exist_ok=True,parents=True)
                fit(path,source,base,truth,order,arm,cutoff,seed,sha_file(definition),held,False)
                fits[k] = sha_file(path/"receipt.json")
                ids = sorted(set(i for batch in order for i in batch))
                costs.append(dict(fold=f,role=role,arm=arm,training_windows=len(ids),
                                  measured_originals=book.measured_file.nunique(),
                                  numerical_originals=0 if role=="measured" else book.numerical_file.nunique()))
                for step in STEPS:
                    model = load(path,step,cutoff)
                    for panel,value in held:
                        d = predict(model,value,arm)
                        assert not d[:,:,0].any()
                        records(rows,panel,f,f"{role}_{arm}",step,seed,panel.base().cpu()+d)
                        band_rows(bands,panel,d,cutoff,role,arm,seed,step,f)
                print("completed complement neural fit",seed,f,role,arm,flush=True)
        if smoke:
            return

    step = with_columns(pd.DataFrame(rows))
    key = ["scope","file","boundary","rate","arm","checkpoint","seed"]
    assert not step.duplicated(key+["lead"]).any() and step.groupby(key).lead.nunique().eq(20).all()
    step.to_csv(out/"physical_leads.csv.gz",index=False,compression=GZIP)
    pd.DataFrame(bands).to_csv(out/"band_scores.csv.gz",index=False,compression=GZIP)
    pd.DataFrame(costs).to_csv(out/"cost.csv",index=False)
    save_receipt(out,"receipt.json",definition=sha_file(definition),fits=fits,
                 updates=len(fits)*STEPS[-1],new_denoises=0,new_confirmation_opened=0)


if __name__=="__main__":
    options = argparse.ArgumentParser(description=__doc__)
    options.add_argument("--seed",type=int,choices=(42,7,109),default=42)
    options.add_argument("--roles",nargs="+",choices=ROLES,default=ROLES)
    options.add_argument("--arms",nargs="+",choices=ARMS,default=ARMS)
    options.add_argument("--smoke",action="store_true")
    args = options.parse_args()
    run(args.seed,args.roles,args.arms,args.smoke)
