"""Train and evaluate the local error operator from the actual frozen published ensemble."""
import argparse
import inspect

import numpy as np
import pandas as pd
import torch

from acquire_poitiers import sha_file, write
from episode_data import Support
from fit_numerical import SHARED, terms
from fit_signed_state import inputs, readouts, schedule
from issue_released import ISSUE, REGISTER, ROOT, TARGET, verified
from issue_training_windows import previous
from local_context_operator import ARMS, SCALE, LocalContextOperator, observed_features, query_features
from native_components_history import SEEDS
from ridge_data import FOLDS, fold_arrays
from run_innovations import read_json
from score_external import GZIP
from train_prefix import configure

OUT = ROOT/"fit"
DIFFERENCE = ROOT/"context_difference"
INITIAL_TRAINER = "82a1bb741d93c46fb8fc52cc074a4f1cb1ee019d1729251acb0d8c095af5dbfd"
INITIAL_MODEL = "89378fe33c20fdd1ca4c4855e9ff7b88778b18c42f07a31131499bc72bbdc68b"
STEPS = (160,480)
CENTER = "full_ensemble"
HISTORY = "strict_full_ensemble"


def fit_inputs(p, helper):
    x = p["x"].cuda().contiguous()
    refs = {k:v.cuda() for k,v in p["refs"].items()}
    c = refs[CENTER]
    rates = torch.as_tensor([r["rate"] for r in p["rows"]],device=x.device)
    observed = [observed_features(s,helper) for s in x.split(8)]
    q = tuple(torch.cat(parts) for parts in zip(*observed))
    q += query_features(x,c,refs[HISTORY],refs["native"],rates)
    assert all(v.isfinite().all() for v in q) and q[0].shape[2]==12 and q[-1].shape[2]==20
    return dict(rows=pd.DataFrame(p["rows"]),y=p["y"].cuda(),c=c,refs=refs,features=q)


def datasets():
    old, identity = previous(include_targets=True)
    new, issued = verified(ISSUE,"issue")
    truth, locked = verified(TARGET,"target")
    assert locked["issue"]==sha_file(ISSUE) and issued["target_values_read"]==0
    key = ("file","boundary","rate")
    assert all(tuple(a[k] for k in key)==tuple(b[k] for k in key) for a,b in zip(new["rows"],truth["rows"]))
    releases = old["predictions"]
    old["refs"] = {k:old["shared"][k] for k in SHARED}
    for k in ("full","strict_full","fit_blend"):
        old["refs"][k+"_ensemble"] = torch.stack([releases[str(s)][k] for s in SEEDS]).mean(0)
    new["refs"][HISTORY] = new["refs"]["history_ensemble"]
    helper = Support()
    return fit_inputs(old,helper), fit_inputs(dict(new,y=truth["y"]),helper), identity


def subset(old,new,ids,more):
    return dict(c=torch.cat((old["c"][ids],new["c"][more])),y=torch.cat((old["y"][ids],new["y"][more])),
                features=tuple(torch.cat((v[ids],w[more])) for v,w in zip(old["features"],new["features"])),
                rows=pd.concat((old["rows"].iloc[ids],new["rows"].iloc[more]),ignore_index=True))


def train_model(p, arm, seed, order, folder, stamp, difference):
    folder.mkdir(parents=True,exist_ok=True)
    saved = folder/"receipt.json"
    if saved.exists():
        old = read_json(saved)
        assert old["definition"]==stamp and read_json(folder/"order.json")==order
        assert all(sha_file(folder/k)==v for k,v in old["products"].items())
        return
    torch.manual_seed(seed)
    net = LocalContextOperator(difference).cuda()
    optimizer = torch.optim.AdamW(net.parameters(),lr=.0008,weight_decay=.001)
    log=[]
    for j,idx in enumerate(order,1):
        step,z = net(*(u[idx] for u in p["features"]),arm)
        before = p["c"][idx]
        mse = ((before+step-p["y"][idx])/SCALE).square()
        if j==1:
            assert torch.equal(before+step,before)
        optimizer.zero_grad(set_to_none=True)
        mse.mean().backward()
        g = torch.nn.utils.clip_grad_norm_(net.parameters(),1.)
        e = net.encoder[0].weight.grad.norm()
        r = net.precision.weight.grad.norm()
        if j==2:
            if arm=="solve_blank":
                assert e.item()==r.item()==0
            else:
                assert e.item()>0 and r.item()>0
        optimizer.step()
        v=(mse.mean(),mse[:,:,:1].mean(),mse[:,:,:5].mean(),mse[:,:,-5:].mean(),step.square().mean(),
           z.var(),g,e,r)
        log.append([j,*torch.stack(v).detach().cpu().tolist()])
        if j in STEPS:
            torch.save(net.state_dict(),folder/f"step{j}.pt")
    assert np.isfinite(log).all()
    pd.DataFrame(log,columns=["step","mse","first","early5","late5","energy","state_var","grad","encoder_grad","ridge_grad"]
                ).to_csv(folder/"train.csv",index=False)
    write(folder/"order.json",order)
    write(saved,dict(definition=stamp,updates=len(log),parameters=sum(w.numel() for w in net.parameters()),
        products={p.name:sha_file(p) for p in folder.iterdir() if p!=saved}))


def restore(folder,j,difference=False):
    weight = folder/f"step{j}.pt"
    assert sha_file(weight)==read_json(folder/"receipt.json")["products"][weight.name]
    net = LocalContextOperator(difference).cuda().eval()
    net.load_state_dict(torch.load(weight,map_location="cpu",weights_only=True))
    return net


@torch.inference_mode()
def predict(net,source,held,arm):
    out=[]
    for j in range(0,len(held),8):
        ix = held[j:j+8]
        u,_ = net(*(v[ix] for v in source["features"]),arm)
        out.append((source["c"][ix]+u).cpu())
    return torch.cat(out)


def run(seed,audit,difference=False):
    configure()
    old,new,note = datasets()
    output = (DIFFERENCE if difference else OUT)/str(seed)
    arms = ARMS[:-1] if difference else ARMS
    protocol = "DIFFERENCE_PROTOCOL.md" if difference else "FIT_PROTOCOL.md"
    output.mkdir(parents=True,exist_ok=True)
    definition = output/"definition.json"
    spec = dict(code=sha_file(__file__), model=sha_file(inspect.getfile(LocalContextOperator)),
                protocol=sha_file(ROOT/protocol),issued=sha_file(ISSUE),
                data_registration=sha_file(REGISTER),target=sha_file(TARGET),previous=note,
                seed=seed,folds=[list(g) for g in FOLDS],arms=list(arms),steps=list(STEPS))
    if definition.exists():
        prior = read_json(definition)
        if not difference and (prior["code"],prior["model"]) == (INITIAL_TRAINER,INITIAL_MODEL):
            spec.update(code=INITIAL_TRAINER,model=INITIAL_MODEL)
        assert prior==spec
    else:
        write(definition,spec)
    stamp = sha_file(definition)
    scores, parts, receipt, coverage = [],[],{},[]
    for fold, groups in enumerate(FOLDS):
        ids,h = fold_arrays(old["rows"].to_dict("records"),groups)
        n,_ = fold_arrays(new["rows"].to_dict("records"),groups)
        source = subset(old,new,ids,n)
        counts = source["rows"].groupby(["file","rate"]).boundary.nunique()
        assert counts.eq(6).all() and set(source["rows"].file).isdisjoint(old["rows"].iloc[h].file)
        order = schedule(source,list(range(len(source["rows"]))),seed+fold)
        coverage.append(dict(fold=fold,training_windows=len(source["rows"]),held=len(h),training_originals=counts.size//2))
        p = inputs(old,h)
        for label,v in old["refs"].items():
            scores.extend(readouts(p,v[h],label,0,seed,"numerical",fold))
        for arm in arms:
            if audit:
                net = LocalContextOperator(difference).cuda()
                delta,state = net(*(v[:2] for v in source["features"]),arm)
                assert delta.count_nonzero().item()==0 and state.isfinite().all()
                (source["c"][:2]+delta-source["y"][:2]).square().mean().backward()
                assert net.output.weight.grad.norm().item()>0
                if difference:
                    example,error,query,direct = (v[:2] for v in source["features"])
                    with torch.no_grad():
                        net.output.weight.normal_()
                        null,_ = net(example,torch.zeros_like(error),query,direct,arm)
                        assert null.count_nonzero().item()==0
                print(fold,arm,"verified finite zero increment and gradient",flush=True)
                continue
            folder = output/str(fold)/arm
            train_model(source,arm,seed,order,folder,stamp,difference)
            receipt[str(folder.relative_to(output))] = sha_file(folder/"receipt.json")
            for j in STEPS:
                y = predict(restore(folder,j,difference),old,h,arm)
                scores.extend(readouts(p,y,arm,j,seed,"numerical",fold))
                parts.extend(terms(p,old["c"][h].cpu(),y,arm,j,seed,fold))
            print(seed,fold,arm,"fit and evaluated",flush=True)
    if audit:
        return
    frame = pd.DataFrame(scores)
    key = ["file","boundary","rate","arm","checkpoint"]
    assert not frame.duplicated(key+["lead"]).any() and frame.groupby(key).lead.nunique().eq(20).all()
    frame = frame.assign(first=frame.mse.where(frame.lead.eq(1)),early5=frame.mse.where(frame.lead.le(5)),
                         late5=frame.mse.where(frame.lead.ge(16)))
    frame.to_csv(output/"physical_leads.csv.gz",index=False,compression=GZIP)
    pd.DataFrame(parts).to_csv(output/"signed_leads.csv.gz",index=False,compression=GZIP)
    pd.DataFrame(coverage).to_csv(output/"coverage.csv",index=False)
    write(output/"receipt.json",dict(definition=stamp,fits=receipt,updates=len(receipt)*STEPS[-1],
        new_native_denoises=0,new_confirmation_opened=0,
        products={k:sha_file(output/k) for k in ("physical_leads.csv.gz","signed_leads.csv.gz","coverage.csv")}))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed",type=int,default=42)
    parser.add_argument("--audit",action="store_true")
    parser.add_argument("--difference",action="store_true")
    args=parser.parse_args()
    run(args.seed,args.audit,args.difference)
