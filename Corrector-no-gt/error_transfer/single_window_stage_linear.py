"""Fit a full-source observation control to the same physical-frame decoder signals."""
import json
from pathlib import Path

import pandas as pd
import torch

from flow import CHECKPOINT, PROTOCOL, Native, sha
from .full_residual_train import atomic_save
from .signed_field_recurrence import UNIT
from .single_window_condition_transport import TAG as PRIOR, load_condition, roles
from .single_window_frozen_observer import state_scores
from .single_window_patch_transport import MODES
from .single_window_residual import BATCH, FRAMES, checkpoint, measures, origins, stratum_weights, summarize
from .single_window_ridge_state import TAG as RIDGE, reconstruction
from .single_window_stage_observer import TAG as NEURAL, WIDTH, collect
from .train_signed_field import R

TAG="single_window_stage_linear"
BASE="flow_current"
ARMS={"linear_decoder":"decoder", "linear_visible":"visible", "linear_clean":"clean", "linear_shifted":"shifted"}
REFERENCES=(BASE,"simple","capacity_simple","decoder_direct")
PAIRS=tuple(("linear_decoder",a) for a in (*[x for x in ARMS if x!="linear_decoder"],*REFERENCES))
PAIRS+=(("linear_clean",BASE),("linear_visible",BASE),("linear_shifted",BASE))
PENALTIES=(.0001,.001,.01,.1,1.,10.,100.,1000.)


def design(data,mode,indices):
    x=torch.cat((data["common"][indices].cuda(),data[mode][indices].cuda()),dim=-1)
    return x-x.mean(dim=1,keepdim=True)


@torch.inference_mode()
def normal_equations(rows,data,mode):
    gram=torch.zeros(WIDTH,WIDTH,device="cuda",dtype=torch.float64)
    cross=torch.zeros(WIDTH,MODES,device="cuda",dtype=torch.float64)
    weights=torch.as_tensor(stratum_weights(rows),device="cuda",dtype=torch.float64)
    for i in range(0,len(rows),BATCH):
        indices=slice(i,i+BATCH)
        x=design(data,mode,indices).flatten(1,2).double()
        y=data["low"][indices].cuda().transpose(2,3).flatten(1,2).double()
        wx=x*(weights[indices]/x.shape[1])[:,None,None]
        gram+=wx.flatten(0,1).T @ x.flatten(0,1)
        cross+=wx.flatten(0,1).T @ y.flatten(0,1)
    scale=gram.diag().clamp_min(1.e-10).sqrt()
    return gram/(scale[:,None]*scale[None,:]),cross/scale[:,None],scale


@torch.inference_mode()
def train(prior,panels):
    fit_rows,fit=panels["fit"]
    held_rows,held=panels["source_selection"]
    selected,entries={},[]
    weights=stratum_weights(held_rows)
    for arm,mode in ARMS.items():
        gram,cross,scale=normal_equations(fit_rows,fit,mode)
        eye=torch.eye(WIDTH,device="cuda",dtype=torch.float64)
        candidates=[(None,torch.zeros_like(cross,dtype=torch.float32))]
        for penalty in PENALTIES:
            value=torch.linalg.solve(gram+penalty*eye,cross)/scale[:,None]
            candidates.append((penalty,value.float()))
        batches=[]
        for i in range(0,len(held_rows),BATCH):
            ids=slice(i,i+BATCH)
            x=design(held,mode,ids)
            target=held["target"][ids].cuda()
            values=[(reconstruction((x@w)@prior.low.T)-target).square().mean((1,2,3,4)) for _,w in candidates]
            batches.append(torch.stack(values,dim=1))
        scores=weights @ torch.cat(batches).cpu().numpy()
        best=int(scores.argmin())
        selected[arm]=candidates[best][1]
        entries.extend(dict(arm=arm,penalty=penalty,held_mse=float(score),selected=i==best)
                       for i,((penalty,_),score) in enumerate(zip(candidates,scores)))
        atomic_save(dict(arm=arm,backbone=sha(CHECKPOINT),weight=selected[arm].cpu()),
                    checkpoint(arm,0,TAG))
        print(arm,entries[-len(candidates)+best],flush=True)
    pd.DataFrame(entries).to_csv(R/f"{TAG}_selection.csv",index=False)
    return selected


@torch.inference_mode()
def score(prior,panels,nets):
    rows,state_rows=[],[]
    for cohort,(cases,data) in panels.items():
        for i in range(0,len(cases),BATCH):
            indices=slice(i,i+BATCH)
            base,truth=data["base"][indices].cuda(),data["y"][indices].cuda()
            x={arm:base+UNIT*reconstruction((design(data,mode,indices)@nets[arm])@prior.low.T)
               for arm,mode in ARMS.items()}
            for arm,forecast in dict(**x,**{BASE:base}).items():
                full=measures(forecast,truth)
                low=state_scores(forecast,truth,prior.low)
                for j,case in enumerate(cases[indices]):
                    meta=dict(dataset=cohort,seed=0,arm=arm,file=case["file"],condition=case["re"],origin=case["start"])
                    rows.append(dict(**meta,**{k:v[j].item() for k,v in full.items()}))
                    state_rows.append(dict(**meta,**{k:v[j].item() for k,v in low.items()}))
    return pd.DataFrame(rows),pd.DataFrame(state_rows)


def run():
    native,prior=Native(),load_condition(BASE)
    ridge=json.loads((R/f"{RIDGE}_verification.json").read_text())
    panels,calls={},{}
    for role,(dataset,n) in roles().items():
        cases=origins(dataset,n)
        assert [[r["file"],r["start"]] for r in cases]==ridge["starts"][role]
        data,calls[role]=collect(native,prior,dataset,cases)
        panels[role]=cases,data
        print(role,len(cases),calls[role],flush=True)
    fitted=train(prior,panels)
    del panels["fit"]
    scores,states=score(prior,panels,fitted)
    previous=R/f"{NEURAL}_windows.csv.gz"
    receipt=R/f"{NEURAL}_verification.json"
    assert sha(previous)==json.loads(receipt.read_text())["output"]
    refs=pd.read_csv(previous).query("arm in @REFERENCES and arm != @BASE")
    path,low_path=(R/f"{TAG}_{tail}.csv.gz" for tail in ("windows","low_windows"))
    table=pd.concat((scores,refs),ignore_index=True)
    table.to_csv(path,index=False)
    states.to_csv(low_path,index=False)
    main=summarize(table,PAIRS)
    main.to_csv(R/f"{TAG}_paired.csv",index=False)
    summarize(states,tuple((a,b) for a,b in PAIRS if b in (*ARMS,BASE))).to_csv(R/f"{TAG}_low_paired.csv",index=False)
    (R/f"{TAG}_verification.json").write_text(json.dumps(
        dict(code=sha(Path(__file__)),backbone=sha(CHECKPOINT),protocol=sha(PROTOCOL),frames=FRAMES,
             reference=sha(receipt),fixed_prior=sha(checkpoint(BASE,0,PRIOR)),calls=calls,
             learned_parameters=WIDTH*MODES,output=sha(path),low_output=sha(low_path),
             weights={arm:sha(checkpoint(arm,0,TAG)) for arm in ARMS}),indent=2)+"\n")
    print(main.query('metric in ["mse","lag4"]').round(5).to_string(index=False))


if __name__=="__main__":
    run()
