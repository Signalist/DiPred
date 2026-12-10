"""Fit and select reliability maps using predictions issued out of physical condition."""
import argparse
import hashlib
import json

import numpy as np
import pandas as pd
import torch

from calibrator import ARMS, Reliability, context_values, strip_context
from fit_probe import FILE, GROUP, SampleWindows, relative_energy, retained
from fit_proposal import CENTER, SCOPES, SEEDS, location
from fit_readout import combine, rows
from kinematics_data import device, digest
from readout_data import FIT, VALID, load_data
from support_data import HERE, token_cache


def data_packs():
    feature = {r:load_data(r,None) for r in FIT+VALID}
    tokens = {r:token_cache(r) for r in FIT+VALID}
    for role in FIT+VALID:
        assert feature[role]["meta"] == tokens[role]["meta"], role
    return feature,tokens


def join(source, tokens, roles):
    base = combine(CENTER,roles,source)
    base["feat"] = strip_context(base["feat"])
    base["target"] = base["target"][...,:2]
    base["norm"] = base["norm"][...,:2]
    for label in ("key","paired","misplaced"):
        base[label] = torch.cat([tokens[r][label] for r in roles]).cuda()
    return base,rows(roles,source).assign(prior=base["risk"].cpu().numpy())


def update(net, data, idx, arm):
    return net(data["feat"][idx],data["proposal"][idx],data["scale"][idx],data["key"][idx],
               context_values({k:data[k][idx] for k in ("paired","misplaced")},arm))


def term(data,ids,c):
    return c.square()*data["norm"][ids]-2*c*data["target"][ids]


def coverage_weights(frame, keep):
    one = frame.iloc[keep].groupby(FILE).prior.mean().groupby(level=[0,1,2]).mean().to_dict()
    return torch.tensor([max(one.get(k,1.),1e-10) for k in frame[GROUP].itertuples(index=False,name=None)],
                        device="cuda",dtype=torch.float32)


def fit_global(data, frame, allowed, weight):
    group=frame.iloc[allowed]
    probability=(1./group.groupby(FILE).prior.transform("size")/
                 group.groupby(GROUP).file.transform("nunique")).to_numpy()
    probability=torch.as_tensor(probability,device="cuda",dtype=torch.float32)/weight[allowed]
    a = data["proposal"][allowed]
    w = probability[:,None,None]
    bound = data["scale"][allowed]
    trial = torch.linspace(0,2,201,device="cuda")
    best = []
    for i in range(a.shape[-1]):
        issued = (trial[:,None,None,None]*a[...,i]).clamp(-bound,bound)
        risk = (w*(issued.square()*data["norm"][allowed,...,i]-2*issued*data["target"][allowed,...,i])).sum((1,2,3))
        best.append(float(trial[risk.argmin()]))
    return best


@torch.no_grad()
def validate(net, va, frame, allowed, arm):
    net.eval()
    cases=[]
    for t in range(0,len(allowed),32):
        ii=allowed[t:t+32]
        c,_,_=update(net,va,ii,arm)
        cases.extend((va["risk"][ii]+term(va,ii,c).sum(-1).mean((1,2))).cpu().tolist())
    return relative_energy(cases,frame.iloc[allowed])


def fit(scope,seed,steps,tr,va,tm,vm,tokens,arms,design,terminal_only):
    proposal = location("proposal",scope,seed,design)
    identifier = json.loads((proposal/"identity.json").read_text())
    coeff = proposal/"projection_coefficients.npz"
    assert identifier["coefficients_sha"]==digest(coeff)
    payload = np.load(coeff)
    tr["proposal"] = torch.from_numpy(payload["train"]).cuda()
    va["proposal"] = torch.from_numpy(payload["validation"]).cuda()
    idx,vidx = (retained(frame,scope) for frame in (tm,vm))
    assert torch.isfinite(tr["proposal"][idx]).all() and torch.isfinite(va["proposal"]).all()
    weight = coverage_weights(tm,idx)
    out = location("fit",scope,seed,design)
    out.mkdir(exist_ok=True)
    globals_ = fit_global(tr,tm,idx,weight)
    for arm in arms:
        torch.manual_seed(seed+100)
        net = Reliability(tr["feat"].shape[-1]).cuda()
        opt = torch.optim.AdamW(net.parameters(),lr=.0015,weight_decay=.0005)
        sampler = SampleWindows(tm,idx,seed+100)
        path = out/f"{arm}.pt"
        logs = []
        best = float("inf")
        stream = hashlib.sha256()
        for step in range(steps+1):
            entry = dict(step=step)
            if step%150 == 0:
                risk = validate(net,va,vm,vidx,arm)
                entry["selection"] = risk
                if risk<best and not terminal_only:
                    selected,best = step,risk
                    torch.save(dict(arm=arm,scope=scope,seed=seed,width=tr["feat"].shape[-1],
                                    weights=net.state_dict(),params=sum(p.numel() for p in net.parameters())),path)
            if step<steps:
                net.train()
                ids=sampler.draw()
                stream.update(ids.tobytes())
                c,gate,att=update(net,tr,ids,arm)
                effect=term(tr,ids,c).sum(-1).mean((1,2))
                loss=(effect/weight[ids]).mean()
                opt.zero_grad(set_to_none=True)
                loss.backward()
                grad=torch.nn.utils.clip_grad_norm_(net.parameters(),3.)
                opt.step()
                entry.update(risk=float((tr["risk"][ids]+effect).mean()), grad=float(grad),
                             body_grad=float(net.query_features[0].weight.grad.norm()),
                             gain_native=float(gate[...,0].mean()),gain_derivative=float(gate[...,1].mean()),
                             attention_max=float(att.amax(-1).mean()))
            logs.append(entry)
        terminal=out/f"{arm}_terminal.pt"
        torch.save(dict(arm=arm,scope=scope,seed=seed,width=tr["feat"].shape[-1],
                        weights=net.state_dict(),params=sum(p.numel() for p in net.parameters())),terminal)
        if terminal_only:
            old=json.loads(path.with_suffix(".json").read_text())
            assert old["steps"]==steps and old["sampler"]==stream.hexdigest()
            pd.DataFrame(logs).to_csv(out/f"{arm}_terminal_training.csv",index=False)
            terminal.with_suffix(".json").write_text(json.dumps(dict(old, weights=digest(terminal),
                        fit_code=digest(HERE/"fit_calibrator.py"),selected=steps),indent=2)+"\n")
            print(scope,seed,arm,"terminal",steps,flush=True)
            continue
        terminal.with_suffix(".json").write_text(json.dumps(dict(arm=arm,scope=scope,seed=seed,
                selected=steps,weights=digest(terminal),global_scale=globals_),indent=2)+"\n")
        assert logs[0]["gain_native"]==logs[0]["gain_derivative"]==1
        assert max(r["body_grad"] for r in logs[1:6])>0 and np.isfinite(best)
        pd.DataFrame(logs).to_csv(out/f"{arm}_training.csv",index=False)
        path.with_suffix(".json").write_text(json.dumps(dict(scope=scope,seed=seed,arm=arm,steps=steps,
            weights=digest(path),code=digest(HERE/"calibrator.py"),fit_code=digest(HERE/"fit_calibrator.py"),
            selected=selected,selection_score=best,training_conditions=identifier["data"],
            oof=digest(proposal/"identity.json"),tokens={r:t["identity"] for r,t in tokens.items()},
            global_scale=globals_,training_windows=len(idx),validation_windows=len(vidx),sampler=stream.hexdigest()
            ),indent=2)+"\n")
        print(scope,seed,arm,selected,round(best,7),flush=True)


def run(scopes,seeds,steps,arms,design,terminal_only):
    device()
    torch.backends.cuda.matmul.allow_tf32=False
    org,tokens=data_packs()
    (tr,tm),(va,vm)=(join(org,tokens,roles) for roles in (FIT,VALID))
    for scope in scopes:
        for seed in seeds:
            fit(scope,seed,steps,tr,va,tm,vm,tokens,arms,design,terminal_only)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--scopes",nargs="+",choices=SCOPES,default=SCOPES)
    p.add_argument("--seeds",nargs="+",type=int,choices=SEEDS,default=(42,))
    p.add_argument("--arms",nargs="+",choices=ARMS,default=ARMS)
    p.add_argument("--steps",type=int,default=900)
    p.add_argument('--design',choices=('blocked','interleaved'),default='blocked')
    p.add_argument('--terminal-only',action='store_true')
    a=p.parse_args()
    run(a.scopes,a.seeds,a.steps,a.arms,a.design,a.terminal_only)
