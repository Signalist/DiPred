"""Refit measured rotating heads with one reference checkpoint per outer fold."""
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import torch

from acquire_poitiers import sha_file,write
from bind_outer_mean import OUT as BINDINGS,load_outer
from episode_data import Support
from fit_rotating import (ARMS,FIXED,LOCK,OUT as ORIGINAL,REFS,ROOT,STEPS,model,model_input,
                          sample_orders,summarize,train)
from observed_attention import rows as physical_rows
from ridge_data import FOLDS,fold_arrays
from run_innovations import read_json
from score_external import GZIP
from spectral_phase_data import load
from train_prefix import configure

OUT=ROOT/"outer_fit"
DEFINITION=ROOT/"outer_fit_definition.json"


@torch.no_grad()
def fold_inputs(p,bound,ix,using_history,helper):
    x=p.x[ix]
    r=torch.tensor([p.rows[i]["rate"] for i in ix],device=x.device)
    v=bound["pure" if using_history else "native"][ix].cuda()
    proxy=p.proxy[ix]
    native=proxy if using_history else p.native[ix]
    chunks=[model_input(x[j:j+8].contiguous(),v[j:j+8],proxy[j:j+8],native[j:j+8],r[j:j+8],helper)
            for j in range(0,len(r),8)]
    return tuple(torch.cat(a) for a in zip(*chunks)),v,p.target[ix]


def register(meta):
    p=ORIGINAL/"screen"/"receipt.json"
    spec=dict(code=sha_file(__file__),protocol=sha_file(ROOT/"OUTER_ANCHOR.md"),
              implementation=sha_file(LOCK),binding=sha_file(BINDINGS/"receipt.json"),
              shared_numerical=sha_file(p),source=meta,seeds=[42],arms=list(ARMS))
    if DEFINITION.exists():
        assert spec==read_json(DEFINITION)
    else:
        write(DEFINITION,spec)


def main():
    configure()
    torch.set_num_threads(4)
    OUT.mkdir(exist_ok=True)
    p,source=load()
    p=p["measured"]
    register(source)
    helper=Support()
    raw=[]
    action=[]
    for f,group in enumerate(FOLDS):
        bound=load_outer(f)
        src,dst=fold_arrays(p.rows,group)
        assert bound["fit"]==src and bound["held"]==dst
        assert torch.equal(bound["native"][dst],p.base.cpu()[dst])
        assert torch.equal(bound["pure"][dst],p.pure.cpu()[dst])
        train_in={k:fold_inputs(p,bound,src,k,helper) for k in (False,True)}
        test_in={k:fold_inputs(p,bound,dst,k,helper) for k in (False,True)}
        order=sample_orders(p.rows,src,42,STEPS[-1])
        for arm in ARMS:
            folder=OUT/f"measured_{f}_42_{arm}"
            train(arm,train_in[arm=="history"],order,42,folder)
        labels=[p.rows[i] for i in dst]
        y=p.target[dst].cpu()
        meta=SimpleNamespace(rows=labels,target=y,mask=torch.ones_like(y[:,0],dtype=torch.bool))
        with torch.no_grad():
            for step in STEPS:
                pred={k:p.refs[k][dst] for k in REFS if k in p.refs}
                pred[FIXED]=bound["native"][dst]
                pred["pure_point"]=bound["pure"][dst]
                for arm in ARMS:
                    m=model(OUT/f"measured_{f}_42_{arm}",step)
                    for fold_name,selection,values in (("source",src,train_in),("held",dst,test_in)):
                        inp,b,t=values[arm=="history"]
                        d=m(*inp,arm)[0]
                        assert d.isfinite().all() and d.double().mean(2).abs().max()<5e-7
                        e=t-b
                        results=torch.stack((e.square().mean((1,2,3,4)),(e-d).square().mean((1,2,3,4)),
                                              (d*e).mean((1,2,3,4)),d.square().mean((1,2,3,4))),1)
                        for j,z in zip(selection,results.cpu().tolist()):
                            q=p.rows[j]
                            action.append(dict(file=q["file"],group=q["group"],origin=q["origin"],rate=q["rate"],
                                               arm=arm,split=fold_name,fold=f,step=step,before=z[0],after=z[1],
                                               dot=z[2],energy=z[3]))
                        if fold_name=="held":
                            pred[arm]=(b+d).cpu()
                            if arm=="history":
                                pred["history_same_base"]=bound["native"][dst]+d.cpu()
                logged=physical_rows(meta,pred,42,step)
                raw.extend(dict(q,modality="measured",fold=f,boundary=labels[l//20%len(dst)]["boundary"])
                           for l,q in enumerate(logged))
        print("correctly bound measured fold",f,"scored",flush=True)
    t=pd.DataFrame(raw)
    identity=["modality","file","rate","origin","checkpoint","arm"]
    assert not t.duplicated([*identity,"lead"]).any() and t.groupby(identity).lead.nunique().eq(20).all()
    t=t.assign(first=t.mse.where(t.lead.eq(1)),early5=t.mse.where(t.lead.le(5)),late5=t.mse.where(t.lead.ge(16)))
    previous=pd.read_csv(ORIGINAL/"screen"/"physical_leads.csv.gz")
    t=pd.concat((t,previous[previous.modality.eq("numerical")]),ignore_index=True)
    t.to_csv(OUT/"physical_leads.csv.gz",index=False,compression=GZIP)
    pd.DataFrame(action).to_csv(OUT/"measured_window_utility.csv",index=False)
    summarize(t,OUT)
    fits={p.parent.name:sha_file(p) for p in OUT.glob("*/receipt.json")}
    write(OUT/"receipt.json",dict(definition=sha_file(DEFINITION),reuse_original_training_code=sha_file(LOCK),
          seeds=[42],models=len(fits),updates=len(fits)*STEPS[-1],rows=len(t),new_native_denoises=0,fits=fits,
          products={z.name:sha_file(z) for z in OUT.glob("*.csv*")}))


if __name__=="__main__":
    main()
