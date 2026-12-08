"""Fit a causal boundary envelope around the same matched signed oscillator readout."""

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch
from torch import nn

from acquire import CACHE
from acquire_poitiers import sha_file,write
from audit_free_increments import diagnostics
from audit_local_opportunity import physical
from data_band import MatchedWindows
from density_model import predict,prepare
from episode_model import UNIT
from fit_broad_coverage import ANCHOR_LABEL,load_supervision
from fit_dictionary import BASIS,COVERAGE,EXPERTS,batches
from fit_dynamic_oscillator import EMPIRICAL,OscillatorReadout,directions,source_dynamic
from fit_horizon_state import save_receipt,verify
from fit_measured_scope import with_columns
from fit_medium_transfer import records
from fit_pairs import AUX,auxiliary
from fit_phase_clock import STEPS,source_order
from hidden_cache import HiddenArchive
from issue_base_broad import original_issued
from issue_direction_panel import KEYS,TAG
from oscillator_opportunity import ISSUED,centered
from prepare_broad_context import OUT as CONTEXT,load_context
from probe_actuation import OUT as PROBE,ROOT
from ridge_data import FOLDS
from run_innovations import read_json
from score_components import checked
from score_external import GZIP
from train_prefix import configure

ARMS=("anchored","offset","anchored_damp","anchored_motion")
FIXED="anchored_fixed"
OUT=ROOT/"boundary_fits"


def envelope(action,scale,rate,offset=False):
    physical_time=.02*rate.reshape(-1,1)*torch.arange(1,action.size(2)+1,dtype=action.dtype,device=action.device)
    time=physical_time/scale.reshape(-1,1)+float(offset)
    weight=(-torch.expm1(-time.square()))[:,None,:,None,None]
    mean=(weight*action).sum(2,keepdim=True)/weight.sum(2,keepdim=True)
    return weight*(action-mean)


class BoundaryReadout(OscillatorReadout):
    def __init__(self):
        super().__init__()
        self.timescale=nn.Linear(12,1)
        nn.init.zeros_(self.timescale.weight)
        nn.init.zeros_(self.timescale.bias)

    def forward(self,data,ids,arm):
        original={"anchored_damp":"damped","anchored_motion":"motion_error"}.get(arm,"oscillator")
        _,a,state=super().forward(data,ids,original)
        pooled=state.mean((2,3,4))
        length=.02+.24*self.timescale(pooled).sigmoid().flatten()
        rate=data.base.pair.item.base.fine.fields[2][ids]
        delta=envelope(a,length,rate,offset=arm=="offset")
        return data.anchor[ids]+delta,delta,length


def train(path,data,truth,draws,held,arm,seed,definition):
    if path and (path/"receipt.json").is_file():
        assert verify(path)["definition"]==definition
        return
    if path:
        path.mkdir(parents=True,exist_ok=True)
    torch.manual_seed(seed)
    model=BoundaryReadout().cuda()
    optimizer=torch.optim.AdamW(model.parameters(),lr=.00065,weight_decay=.001)
    raw,validation=[],[]
    start=perf_counter()
    for step,batch in enumerate(draws,1):
        ids=torch.as_tensor(batch,device=truth.device)
        output,d,scale=model(data,ids,arm)
        error=(output-truth[ids]).square()
        optimizer.zero_grad(set_to_none=True)
        (error.mean()/UNIT**2).backward()
        grad=torch.nn.utils.clip_grad_norm_(model.parameters(),.8)
        head,clock,query=(m.weight.grad.norm() for m in (model.decode[-1],model.timescale,model.query[0]))
        if step==1:
            assert torch.equal(output,data.anchor[ids]) and head>0
        if step==2:
            assert clock>0 and query>0
        optimizer.step()
        stats=(error.mean(),error[:,:,0].mean(),error[:,:,:5].mean(),error[:,:,-5:].mean(),d.square().mean(),
               d.mean(2).abs().amax(),scale.mean(),scale.std(),grad,head,clock,query)
        raw.append([step,perf_counter()-start,*torch.stack(stats).detach().cpu().tolist()])
        if path and step in STEPS:
            torch.save(model.state_dict(),path/f"step{step}.pt")
        if path and step%48==0:
            panel,dev=held
            estimate,delta=predict(model,dev,arm)
            e=(estimate-panel.data["y"]).square()
            defect=float(delta.mean(2).abs().amax())
            assert defect<2e-8
            validation.append([step,float(e.mean()),float(e[:,:,0].mean()),float(e[:,:,-5:].mean()),defect])
    names=("step","seconds","mse","first","early5","late5","energy","mean_defect","tau_mean_s","tau_std_s",
           "gradient","head_grad","clock_grad","query_grad")
    assert np.isfinite(raw).all()
    if not path:
        print(f"{arm}: initial zero increment and active clock gradient",flush=True)
        return
    pd.DataFrame(raw,columns=names).to_csv(path/"train.csv",index=False)
    pd.DataFrame(validation,columns=("step","mse","first","late5","mean_defect")).to_csv(path/"validation.csv",index=False)
    save_receipt(path,"receipt.json",definition=definition,seed=seed,arm=arm,updates=len(draws),
                 examples=draws.size,parameters=sum(v.numel() for v in model.parameters()))


def restore(path,step):
    name=f"step{step}.pt"
    assert sha_file(path/name)==read_json(path/"receipt.json")["products"][name]
    result=BoundaryReadout().cuda().eval()
    result.load_state_dict(torch.load(path/name,map_location="cpu",weights_only=True))
    return result


def run(smoke,seed):
    signed=verify(ISSUED)
    archive=CACHE/signed["archive"]
    assert signed["archive_hash"]==sha_file(archive) and signed["future_reads"]==0
    phases=torch.load(archive,map_location="cpu",weights_only=True)
    held_rows=checked(ISSUED,"roster.csv").reset_index().set_index(["fold",*KEYS])
    source=original_issued()["x"]
    clocks=checked(PROBE,"predictions.csv")
    registry=checked(CONTEXT,"source_roster.csv")
    supervision=load_supervision()
    bank,cache=MatchedWindows(),HiddenArchive()
    cov,basis,experts,aux=map(verify,(COVERAGE,BASIS,EXPERTS,AUX))
    work=OUT/str(seed)
    spec=work/"definition.json"
    setup=dict(code=sha_file(__file__),protocol=sha_file(ROOT/"BOUNDARY_PROTOCOL.md"),
               state=sha_file(PROBE/"receipt.json"),context=sha_file(CONTEXT/"receipt.json"),
               issued=sha_file(ISSUED/"receipt.json"),seed=seed,arms=list(ARMS),checkpoints=list(STEPS),data=bank.provenance)
    if not smoke:
        work.mkdir(exist_ok=True,parents=True)
        if not spec.is_file():
            write(spec,setup)
        assert read_json(spec)==setup
    predictions,metrics,draws_record,products=[],[],[],{}
    for fold,groups in enumerate(FOLDS):
        rows=registry[registry.fold.eq(fold)].reset_index(drop=True)
        base,indices=load_context(fold,"cuda")
        assert indices==rows.source_row.to_list() and set(rows.group).isdisjoint(groups)
        option=source_dynamic(source[indices],rows,clocks,fold)["oscillator"]
        train_=directions(base,{"oscillator":option.to(base.anchor)})
        y=supervision["y"][indices].to(base.anchor)
        draws=source_order(rows,seed+fold)
        if smoke:
            for arm in ARMS:
                train(None,train_,y,draws[:5],None,arm,seed,None)
            return
        _,_,_,panels=batches(bank,cache,fold,cov,basis,experts)
        sample,item,p=next(q for q in panels if q[0].scope==TAG)
        index=pd.MultiIndex.from_frame(sample.data["rows"].assign(fold=fold)[["fold",*KEYS]])
        selected=held_rows.loc[index,"index"].to_list()
        context=prepare(item,p,sample.data["x"],auxiliary(fold,aux))
        dev=directions(context,{"oscillator":phases["ordered"][selected].to(p)})
        fixed=physical(dev.vectors["oscillator"]/3,p)
        rate=context.pair.item.base.fine.fields[2]
        records(predictions,sample,fold,ANCHOR_LABEL,0,seed,p.cpu())
        records(predictions,sample,fold,EMPIRICAL,0,seed,(p+centered(fixed)).cpu())
        records(predictions,sample,fold,FIXED,0,seed,(p+envelope(fixed,p.new_full((len(p),),.14),rate)).cpu())
        draws_record.append(pd.DataFrame(dict(fold=fold,step=np.repeat(np.arange(1,481),8),slot=np.tile(np.arange(8),480),
                                               source_row=rows.source_row.iloc[draws.flatten()].to_numpy())))
        for arm in ARMS:
            name=f"{fold}/{arm}"
            path=work/name
            train(path,train_,y,draws,(sample,dev),arm,seed,sha_file(spec))
            products[name]=sha_file(path/"receipt.json")
            for step in STEPS:
                point,delta=predict(restore(path,step),dev,arm)
                records(predictions,sample,fold,arm,step,seed,point.cpu())
                if step==STEPS[-1]:
                    diagnostics(metrics,sample,arm,fold,sample.data["y"]-p,delta)
            print(f"Fold {fold}: {arm} completed {len(draws)} steps",flush=True)
    with_columns(pd.DataFrame(predictions)).to_csv(work/"physical_leads.csv.gz",index=False,compression=GZIP)
    pd.concat(metrics,ignore_index=True).to_csv(work/"action_leads.csv.gz",index=False,compression=GZIP)
    pd.concat(draws_record,ignore_index=True).to_csv(work/"draws.csv.gz",index=False,compression=GZIP)
    save_receipt(work,"receipt.json",definition=sha_file(spec),products_by_fit=products,
                 updates=len(products)*STEPS[-1],new_native_denoises=0,new_confirmation_opened=0)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--seed",type=int,default=42)
    cli.add_argument("--smoke",action="store_true")
    args=cli.parse_args()
    configure()
    torch.backends.cuda.matmul.allow_tf32=False
    run(args.smoke,args.seed)
