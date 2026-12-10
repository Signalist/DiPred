"""Evaluate matched, lagged covariance orientations using measured supervision."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

from acquire import CACHE
from acquire_poitiers import sha_file,write
from build_direct_oof import OUT as DIRECT,data_source,fold_data
from cross_covariance import ARMS,LagReadout,prepare
from fit_coupling import decompose
from fit_measured_scope import STEPS,with_columns
from fit_signed_state import inputs,readouts,schedule
from local_context_operator import SCALE
from physical_scores import fit_scores
from run_innovations import read_json
from score_components import checked
from score_external import GZIP

ROOT = Path(__file__).resolve().parent
OUT = ROOT/"cross_covariance"
BASE_FIT = ROOT/"fit"


def cues(part,arm):
    a,e,q,c,_ = part
    return a,e,q,c[arm]


def train(folder,features,base,truth,order,seed,stamp):
    folder.mkdir(parents=True,exist_ok=True)
    receipt = folder/"receipt.json"
    if receipt.exists():
        r = read_json(receipt)
        assert r["definition"]==stamp and read_json(folder/"order.json")==order
        assert all(sha_file(folder/k)==v for k,v in r["products"].items())
        return
    torch.manual_seed(seed)
    net = LagReadout().cuda()
    opt = torch.optim.AdamW(net.parameters(),lr=.0004,weight_decay=.001)
    trace = []
    for step,idx in enumerate(order,1):
        d,z,c = net(*(v[idx] for v in features))
        error = ((base[idx]+d-truth[idx])/SCALE).square()
        if step<=2:
            assert d.mean(dim=2).abs().amax()<2e-8
        if step==1:
            assert not d.any()
        opt.zero_grad(set_to_none=True)
        error.mean().backward()
        g = nn.utils.clip_grad_norm_(net.parameters(),.8)
        c_grad = net.cross[0].weight.grad.norm()
        if step==2:
            assert c_grad>0
        opt.step()
        r = (error.mean(),error[:,:,0].mean(),error[:,:,:5].mean(),error[:,:,-5:].mean(),
             d.square().mean(),z.var(),c.var(),g,c_grad)
        trace.append((step,*torch.stack(r).detach().cpu().tolist()))
        if step in STEPS:
            torch.save(net.state_dict(),folder/f"step{step}.pt")
    assert np.isfinite(trace).all()
    cols = ("step","mse","first","early5","late5","energy","state_variance","covariance_variance",
            "grad","covariance_grad")
    pd.DataFrame(trace,columns=cols).to_csv(folder/"train.csv",index=False)
    write(folder/"order.json",order)
    write(receipt,dict(definition=stamp,updates=len(trace),parameters=sum(p.numel() for p in net.parameters()),
          products={p.name:sha_file(p) for p in folder.iterdir() if p!=receipt}))


def restore(path,step):
    filename = path/f"step{step}.pt"
    assert sha_file(filename)==read_json(path/"receipt.json")["products"][filename.name]
    net = LagReadout().cuda().eval()
    net.load_state_dict(torch.load(filename,map_location="cpu",weights_only=True))
    return net


@torch.inference_mode()
def predict(net,fields):
    predictions = [net(*choices)[0].cpu() for choices in zip(*(v.split(8) for v in fields))]
    result = torch.cat(predictions)
    assert result.mean(dim=2).abs().amax()<2e-8
    return result


def run(seeds):
    history,groups,keys = data_source()
    library = DIRECT/"receipt.json"
    receipt = read_json(library)
    blob = CACHE/receipt["pack"]
    assert sha_file(blob)==receipt["pack_sha256"] and receipt["no_stored_future_targets"]
    data = torch.load(blob,map_location="cpu",weights_only=True)
    assert data["definition"]==receipt["definition"]
    for seed in seeds:
        out = OUT/str(seed)
        out.mkdir(parents=True,exist_ok=True)
        mark = out/"definition.json"
        spec = dict(code=sha_file(__file__),model=sha_file(ROOT/"cross_covariance.py"),
                    extractor=sha_file(ROOT/"coupled_state.py"),
                    protocol=sha_file(ROOT/"COVARIANCE_PROTOCOL.md"),
                    archive=keys,direct=sha_file(library),seed=seed,steps=list(STEPS),arms=list(ARMS))
        if not mark.exists():
            write(mark,spec)
        assert read_json(mark)==spec
        scores,components,projections,models = [],[],[],{}
        for fold,h in enumerate(groups):
            source,truth,held,idx,scope = fold_data(history,h,fold)
            direct = data["folds"][fold]
            order_keys = ["file","group","boundary","rate"]
            assert direct["source"]==source["rows"][order_keys].to_dict("records")
            assert direct["outer"]==held["rows"][order_keys].to_dict("records") and direct["scope"]==scope
            assert set(source["rows"].group).isdisjoint(held["rows"].group)
            a,z = direct["source_issue"],direct["outer_issue"]
            fit = prepare(source,a.cuda())
            test = prepare(held,z.cuda())
            order = schedule(source,list(range(len(a))),seed+fold)
            y = inputs(truth,idx)
            train_targets = inputs(source,list(range(len(a))))
            scores.extend(dict(r,scope=scope) for r in readouts(y,z,"fixed_direct",0,seed,"measured",fold))
            for tag,v in (("fit",fit),("outer",test)):
                projections.extend(dict(r,clock=label,split=tag,fold=fold,scope=scope)
                                   for label,r in zip(("adjacent",".04_seconds"),v[-1]))
            for arm in ARMS:
                code = f"{fold}/{arm}"
                location = out/code
                train(location,cues(fit,arm),a.cuda(),source["y"],order,seed,sha_file(mark))
                models[code] = sha_file(location/"receipt.json")
                for step in STEPS:
                    net = restore(location,step)
                    delta = predict(net,cues(test,arm))
                    scores.extend(dict(r,scope=scope) for r in readouts(y,z+delta,arm,step,seed,"measured",fold))
                    components.extend(decompose(y,z,delta,arm,fold,seed,scope,step,"outer"))
                    if step==STEPS[-1]:
                        delta_source = predict(net,cues(fit,arm))
                        components.extend(decompose(train_targets,a,delta_source,arm,fold,seed,scope,step,"fit"))
                print(seed,fold,arm,"covariance fit complete",flush=True)
        frame = with_columns(pd.DataFrame(scores))
        names = ["scope","file","boundary","seed","rate","arm","checkpoint"]
        assert not frame.duplicated(names+["lead"]).any() and frame.groupby(names).lead.nunique().eq(20).all()
        pairs = [(a,"fixed_direct") for a in ARMS]
        pairs += [(ARMS[0],r) for r in (*ARMS[1:],"graph_signed","graph_motion","node_motion")]
        previous = checked(BASE_FIT/"42","physical_leads.csv.gz")
        previous = previous[previous.arm.isin(("graph_signed","graph_motion","node_motion"))]
        table = fit_scores(pd.concat((frame,previous),ignore_index=True),pairs,STEPS)
        files = {"physical_leads.csv.gz":frame,"alignment.csv.gz":pd.DataFrame(components),
                 "covariance_identity.csv":pd.DataFrame(projections),"paired.csv":table}
        for name,value in files.items():
            value.to_csv(out/name,index=False,compression=GZIP if name.endswith(".gz") else None)
        write(out/"receipt.json",dict(definition=sha_file(mark),fits=models,updates=len(models)*STEPS[-1],
              new_native_denoises=0,new_confirmation_opened=0,products={k:sha_file(out/k) for k in files}))
        print(table.query("view=='full'&rate==0&checkpoint==480&metric=='mse'")[
              ["scope","arm","reference","effect_pct","file_lo","file_hi","group_lo","group_hi"]]
              .round(5).to_string(index=False))


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seeds",type=int,choices=(42,7,109),nargs="+",default=[42])
    run(p.parse_args().seeds)
