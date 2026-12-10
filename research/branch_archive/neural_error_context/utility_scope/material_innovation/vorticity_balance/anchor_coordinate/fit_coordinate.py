"""Fit one free residual decoder using different lawful training addition points."""
import argparse

import numpy as np
import pandas as pd
import torch

from acquire_poitiers import sha_file, write
from canonical_fields import ROOT, configuration, source, supervision_table
from fit_signed_state import BASE, PURE, inputs, readouts, schedule
from run_innovations import read_json
from score_external import GZIP
from signed_state_model import COMMON_SCALE, SignedState
from train_prefix import configure

OUT = ROOT / "fit"
STEPS = (160, 480)
ARMS = {
    "fixed": ("fixed", False, True, True, False),
    "cross_residual": ("crossfit", True, True, True, False),
    "cross_common": ("crossfit", False, True, True, False),
    "seen_residual": ("matched_seen", True, True, True, False),
    "seen_common": ("matched_seen", False, True, True, False),
    "no_support": ("crossfit", False, True, False, False),
    "history_query": ("crossfit", False, False, True, False),
    "zero_native": ("crossfit", False, False, True, True),
}


@torch.no_grad()
def bank(p, ids, issued, alternatives, arm):
    other, residual, native, support, pure = ARMS[arm]
    c = issued[ids, int(pure)]
    a = c if other == "fixed" else alternatives[other]
    first = configuration(p, ids, c, c, native, support)
    second = configuration(p, ids, c, a, native, support)
    features = tuple(torch.cat((f,g)) for f,g in zip(first,second))
    return torch.cat((c,a if residual else c)), features, p["y"][ids].repeat(2,1,1,1,1)


def draws(old, ids, seed):
    original = schedule(old, ids, seed)
    assert len(original) == STEPS[-1]
    lookup = {v:j for j,v in enumerate(ids)}
    n = len(ids)
    order = [[lookup[j]+n*((step+i//2)%2) for i,j in enumerate(batch)] for step,batch in enumerate(original)]
    assert all(sum(i>=n for i in batch)==4 for batch in order)
    return order


def fit(variables, order, arm, folder, stamp, seed):
    folder.mkdir(parents=True, exist_ok=True)
    receipt = folder / "receipt.json"
    if receipt.exists():
        state = read_json(receipt)
        assert state["definition"] == stamp and read_json(folder/"order.json") == order
        assert all(sha_file(folder/k)==v for k,v in state["products"].items())
        return
    torch.manual_seed(seed)
    net = SignedState().cuda()
    optimizer = torch.optim.AdamW(net.parameters(), lr=.0008, weight_decay=.001)
    center, features, target = variables
    rows = []
    for i,ids in enumerate(order,1):
        delta, state = net(*(a[ids] for a in features), "parallel")
        err = ((center[ids]+delta-target[ids])/COMMON_SCALE).square()
        if i==1:
            assert delta.count_nonzero().item()==0
        optimizer.zero_grad(set_to_none=True)
        err.mean().backward()
        g = torch.nn.utils.clip_grad_norm_(net.parameters(),1.)
        q = net.query.weight.grad.norm()
        s = net.error.weight.grad.norm()
        if i==2:
            assert q.item()>0
            assert s.item()>0 if ARMS[arm][3] else s.item()==0
        optimizer.step()
        v = (err.mean(),err[:,:,:1].mean(),err[:,:,:5].mean(),err[:,:,-5:].mean(),g,q,s,delta.square().mean(),state.var())
        rows.append([i,*torch.stack(v).detach().cpu().tolist()])
        if i in STEPS:
            torch.save(net.state_dict(),folder/f"step{i}.pt")
    assert np.isfinite(rows).all()
    pd.DataFrame(rows,columns=["step","mse","first","early5","late5","grad","query_grad","support_grad","energy","state_var"]
                ).to_csv(folder/"train.csv",index=False)
    write(folder/"order.json",order)
    write(receipt,dict(definition=stamp,parameters=sum(p.numel() for p in net.parameters()),updates=len(rows),
                       products={p.name:sha_file(p) for p in folder.iterdir() if p!=receipt}))


def restore(folder, step):
    f = folder / f"step{step}.pt"
    assert sha_file(f) == read_json(folder/"receipt.json")["products"][f.name]
    net = SignedState().cuda().eval().requires_grad_(False)
    net.load_state_dict(torch.load(f,map_location="cuda",weights_only=True))
    return net


@torch.no_grad()
def issue(panel, indices, model, arm):
    _,_,native,support,pure = ARMS[arm]
    r = panel["refs"][PURE if pure else BASE]
    prediction,directions = [],[]
    for s in range(0,len(indices),8):
        ids = indices[s:s+8]
        c = r[ids]
        features = configuration(panel,ids,c,c,native,support)
        step,state = model(*features,"parallel")
        residual = panel["y"][ids]-c
        prediction.append((c+step).cpu())
        directions.append(torch.stack((residual.square().mean((1,3,4)),(2*residual*step).mean((1,3,4)),
                                       step.square().mean((1,3,4))),-1).cpu())
    return torch.cat(prediction),torch.cat(directions)


def main(seed, arms, audit):
    configure()
    torch.set_num_threads(4)
    data, records, proof = source()
    original = data["old"]
    out = OUT/str(seed)
    out.mkdir(exist_ok=True,parents=True)
    table = out/"target_coordinates.csv"
    supervision_table(data,records).to_csv(table,index=False)
    if audit:
        ids,_,center,alt = records[0]
        a,b = (bank(original,ids,center,alt,k) for k in ("cross_residual","cross_common"))
        assert all(torch.equal(x,y) for x,y in zip(a[1],b[1])) and torch.equal(a[2],b[2])
        assert not torch.equal(a[0],b[0])
        print("Only training addition points differ; legal inputs and true targets are identical.",flush=True)
        return
    definition = out/"definition.json"
    spec = dict(code=sha_file(__file__),loader=sha_file(ROOT/"canonical_fields.py"),protocol=sha_file(ROOT/"PROTOCOL.md"),
                sources=proof,seed=seed,arms=list(arms),steps=list(STEPS),expanded_fold=0)
    if definition.exists():
        assert read_json(definition)==spec
    else:
        write(definition,spec)
    stamp = sha_file(definition)
    physical, terms, models = [],[],{}
    for fold,(ids,held,center,alternative) in records.items():
        sets = [("old",original,held)]
        if fold==0:
            other = data["expanded"]
            sets.append(("expanded",other,list(range(len(other["x"])))))
        matrices = [(tag,p,s,inputs(p,s)) for tag,p,s in sets]
        for tag,p,s,batch in matrices:
            for key,field in p["refs"].items():
                physical.extend(readouts(batch,field[s],key,0,seed,tag,fold))
        order = draws(original,ids,seed+fold)
        for arm in arms:
            key = f"{fold}/{arm}"
            folder = out/key
            variables = bank(original,ids,center,alternative,arm)
            fit(variables,order,arm,folder,stamp,seed)
            models[key] = sha_file(folder/"receipt.json")
            for j in STEPS:
                model = restore(folder,j)
                for tag,p,s,batch in matrices:
                    pred,measure = issue(p,s,model,arm)
                    physical.extend(readouts(batch,pred,arm,j,seed,tag,fold))
                    for row, values in zip(batch.rows, measure.tolist()):
                        terms.extend(dict(panel=tag,file=row["file"],group=row["group"],boundary=row["boundary"],
                            rate=row["rate"],lead=t,checkpoint=j,seed=seed,arm=arm,anchor_mse=v[0],twice_dot=v[1],energy=v[2])
                            for t,v in enumerate(values,1))
            print(seed,fold,arm,"fit and evaluated",flush=True)
    raw = pd.DataFrame(physical)
    indices = ["panel","file","boundary","rate","arm","checkpoint","seed"]
    assert not raw.duplicated(indices+["lead"]).any() and raw.groupby(indices).lead.nunique().eq(20).all()
    raw = raw.assign(first=raw.mse.where(raw.lead.eq(1)),early5=raw.mse.where(raw.lead.le(5)),late5=raw.mse.where(raw.lead.ge(16)))
    raw.to_csv(out/"physical_leads.csv.gz",index=False,compression=GZIP)
    pd.DataFrame(terms).to_csv(out/"signed_leads.csv.gz",index=False,compression=GZIP)
    write(out/"receipt.json",dict(definition=stamp,fits=models,updates=len(models)*STEPS[-1],new_native_denoises=0,
          new_confirmation_opened=0,products={name:sha_file(out/name) for name in ("physical_leads.csv.gz",
          "signed_leads.csv.gz","target_coordinates.csv")}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed",type=int,default=42)
    parser.add_argument("--arms",nargs="+",choices=ARMS,default=list(ARMS))
    parser.add_argument("--audit",action="store_true")
    args = parser.parse_args()
    main(args.seed,args.arms,args.audit)
