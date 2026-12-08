"""Learn a bounded, zero-window-mean correction in an observation-derived signed direction."""

import argparse
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch

from acquire import CACHE
from acquire_poitiers import sha_file,write
from audit_direction import time_derivative
from audit_free_increments import diagnostics
from audit_local_opportunity import blocks,direction,physical
from data_band import MatchedWindows
from density_model import predict,prepare
from episode_model import UNIT
from fit_broad_coverage import ANCHOR_LABEL,load_supervision
from fit_dictionary import BASIS,COVERAGE,EXPERTS,batches
from fit_dynamics import measure
from fit_horizon_state import save_receipt,verify
from fit_measured_scope import with_columns
from fit_medium_transfer import records
from fit_pairs import AUX,auxiliary
from fit_phase_clock import STEPS,source_order
from hidden_cache import HiddenArchive
from intersection import field,orthogonal,patches
from issue_base_broad import original_issued
from issue_direction_panel import KEYS,TAG
from oscillator_opportunity import ISSUED,centered,extrapolate
from pair_model import PairCorrection
from prepare_broad_context import OUT as CONTEXT,load_context
from probe_actuation import OUT as PROBE,ROOT
from ridge_data import FOLDS
from run_innovations import read_json
from score_components import checked
from score_direction_panel import equal_amplitude
from score_external import GZIP
from train_prefix import configure

ARMS=("oscillator","constant","reversed","damped","motion_error")
OUT=ROOT/"dynamic_fits"
CAP=.30
EMPIRICAL="fixed_dynamic"


@dataclass
class DirectionInputs:
    base: object
    vectors: dict
    unit: dict

    @property
    def anchor(self):
        return self.base.anchor

    def __len__(self):
        return len(self.base)


def directions(base,forecasts):
    oscillation=centered(base.anchor)
    amplitude=CAP*time_derivative(base.anchor).double().square().mean((1,2,3,4),keepdim=True).sqrt()
    y={k:centered(v)-oscillation for k,v in forecasts.items()}
    y["damped"]=-oscillation
    packed={}
    for k,v in y.items():
        raw=field(orthogonal(patches(v).double(),base.axes),v)
        packed[k]=blocks(equal_amplitude(raw,amplitude))
    return DirectionInputs(base,packed,{k:direction(y) for k,y in packed.items()})


class OscillatorReadout(PairCorrection):
    def forward(self,x,ids,mode):
        arm="oscillator" if mode=="motion_error" else mode
        read="motion_odd" if mode=="motion_error" else "paired_error"
        _,raw,state=super().forward(x.base.pair,ids,read)
        unit=x.unit[arm][ids]
        d=x.vectors[arm][ids]
        score=(blocks(raw)*unit).sum(-1,keepdim=True)/(UNIT*np.sqrt(unit.shape[-1]))
        delta=centered(physical(score.tanh()*d,raw))
        return x.anchor[ids]+delta,delta,state


def train(path,data,truth,draws,held,arm,seed,definition):
    if path and (path/"receipt.json").is_file():
        assert verify(path)["definition"]==definition
        return
    if path:
        path.mkdir(parents=True,exist_ok=True)
    torch.manual_seed(seed)
    model=OscillatorReadout().cuda()
    opt=torch.optim.AdamW(model.parameters(),lr=.00065,weight_decay=.001)
    raw,validation=[],[]
    begin=perf_counter()
    for step,ids_ in enumerate(draws,1):
        ids=torch.as_tensor(ids_,device=truth.device)
        y,d,state=model(data,ids,arm)
        error=(y-truth[ids]).square()
        opt.zero_grad(set_to_none=True)
        (error.mean()/UNIT**2).backward()
        g=torch.nn.utils.clip_grad_norm_(model.parameters(),.8)
        head,query,value=(layer.weight.grad.norm() for layer in (model.decode[-1],model.query[0],model.value[0]))
        if step==1:
            assert torch.equal(y,data.anchor[ids]) and head>0
        if step==2:
            assert query>0 and value>0
        opt.step()
        stats=(error.mean(),error[:,:,0].mean(),error[:,:,:5].mean(),error[:,:,-5:].mean(),d.square().mean(),
               d.mean(dim=2).abs().max(),state.var(unbiased=False),g,head,query,value)
        raw.append([step,perf_counter()-begin,*torch.stack(stats).detach().cpu().tolist()])
        if path and step in STEPS:
            torch.save(model.state_dict(),path/f"step{step}.pt")
        if path and step%48==0:
            panel,dev=held
            pred,delta=predict(model,dev,arm)
            max_drift=float(delta.mean(dim=2).abs().amax())
            assert max_drift<2e-8
            validation.append([step,*measure(panel,pred),max_drift])
    assert np.isfinite(raw).all()
    if not path:
        print(f"{arm} smoke: zero initial increment and nonzero readout gradients",flush=True)
        return
    names=("step","seconds","mse","first","early5","late5","action_energy","zero_mean_defect",
           "state_variance","gradient","head_grad","query_grad","value_grad")
    pd.DataFrame(raw,columns=names).to_csv(path/"train.csv",index=False)
    columns=("step","mse","mse_2_20","first","early5","late5","zero_mean_defect")
    pd.DataFrame(validation,columns=columns).to_csv(path/"validation.csv",index=False)
    save_receipt(path,"receipt.json",definition=definition,seed=seed,arm=arm,updates=len(draws),
                 examples=draws.size,parameters=sum(p.numel() for p in model.parameters()))


def restore(path,step):
    name=f"step{step}.pt"
    assert sha_file(path/name)==read_json(path/"receipt.json")["products"][name]
    model=OscillatorReadout().cuda().eval()
    model.load_state_dict(torch.load(path/name,map_location="cpu",weights_only=True))
    return model


def source_dynamic(past,row,previous,fold):
    source=previous[previous.fold.eq(fold)&previous.part.eq("source_inner")]
    keys=pd.MultiIndex.from_frame(row[KEYS])
    result={}
    for arm in ("oscillator","constant","reversed"):
        label="mean" if arm=="constant" else "ordered"
        available=source[source.arm.eq(label)].set_index(KEYS)
        frequency=available.loc[keys,"predicted_hz"].to_numpy()
        x=past.flip(2) if arm=="reversed" else past
        result[arm]=extrapolate(x,frequency,row.rate.to_numpy())
    return result


def run(smoke,seed):
    direction_receipt=verify(ISSUED)
    storage=CACHE/direction_receipt["archive"]
    assert sha_file(storage)==direction_receipt["archive_hash"] and direction_receipt["future_reads"]==0
    phase=torch.load(storage,map_location="cpu",weights_only=True)
    held_rows=checked(ISSUED,"roster.csv").reset_index().set_index(["fold",*KEYS])
    source=original_issued()["x"]
    clocks=checked(PROBE,"predictions.csv")
    registry=checked(CONTEXT,"source_roster.csv")
    supervision=load_supervision()
    bank,cache=MatchedWindows(),HiddenArchive()
    cov,basis,experts,aux=map(verify,(COVERAGE,BASIS,EXPERTS,AUX))
    work=OUT/str(seed)
    spec=work/"definition.json"
    setup=dict(code=sha_file(__file__),protocol=sha_file(ROOT/"DYNAMIC_PROTOCOL.md"),frequency=sha_file(PROBE/"receipt.json"),
               direction=sha_file(ISSUED/"receipt.json"),context=sha_file(CONTEXT/"receipt.json"),seed=seed,
               arms=list(ARMS),cap=CAP,checkpoints=list(STEPS),data=bank.provenance)
    if not smoke:
        work.mkdir(exist_ok=True,parents=True)
        if not spec.is_file():
            write(spec,setup)
        assert read_json(spec)==setup
    records_,metrics,ledger,products=[],[],[],{}
    for fold,groups in enumerate(FOLDS):
        rows=registry[registry.fold.eq(fold)].reset_index(drop=True)
        base,indices=load_context(fold,"cuda")
        assert rows.source_row.to_list()==indices and set(rows.group).isdisjoint(groups)
        y=supervision["y"][indices].to(base.anchor)
        moving=source_dynamic(source[indices],rows,clocks,fold)
        train_=directions(base,{k:v.to(base.anchor) for k,v in moving.items()})
        draws=source_order(rows,seed+fold)
        if smoke:
            for arm in ARMS:
                train(None,train_,y,draws[:5],None,arm,seed,None)
            return
        _,_,_,panels=batches(bank,cache,fold,cov,basis,experts)
        sample,item,p=next(q for q in panels if q[0].scope==TAG)
        keys=pd.MultiIndex.from_frame(sample.data["rows"].assign(fold=fold)[["fold",*KEYS]])
        selected=held_rows.loc[keys,"index"].to_list()
        legal=prepare(item,p,sample.data["x"],auxiliary(fold,aux))
        dev=directions(legal,{k:phase[a][selected].to(p) for k,a in (("oscillator","ordered"),
                          ("constant","constant"),("reversed","reversed"))})
        records(records_,sample,fold,ANCHOR_LABEL,0,seed,p.cpu())
        fixed=centered(physical(dev.vectors["oscillator"]/3,p))
        records(records_,sample,fold,EMPIRICAL,0,seed,(p+fixed).cpu())
        ledger.append(pd.DataFrame(dict(fold=fold,step=np.repeat(np.arange(1,481),8),slot=np.tile(np.arange(8),480),
                                        source_row=rows.source_row.iloc[draws.flatten()].to_numpy())))
        for arm in ARMS:
            name=f"{fold}/{arm}"
            path=work/name
            train(path,train_,y,draws,(sample,dev),arm,seed,sha_file(spec))
            products[name]=sha_file(path/"receipt.json")
            for step in STEPS:
                point,action=predict(restore(path,step),dev,arm)
                records(records_,sample,fold,arm,step,seed,point.cpu())
                if step==STEPS[-1]:
                    diagnostics(metrics,sample,arm,fold,sample.data["y"]-p,action)
            print(f"Fold {fold}: {arm} completed {len(draws)} steps",flush=True)
    with_columns(pd.DataFrame(records_)).to_csv(work/"physical_leads.csv.gz",index=False,compression=GZIP)
    pd.concat(metrics,ignore_index=True).to_csv(work/"action_leads.csv.gz",index=False,compression=GZIP)
    pd.concat(ledger,ignore_index=True).to_csv(work/"draws.csv.gz",index=False,compression=GZIP)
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
