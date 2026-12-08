"""Separate forward dependence from cross-step credit on the same state reader."""

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch

from audit_coverage import write
from fit_blend import STEPS, draws
from fit_dynamic import setup
from fit_phase import GZIP, output_rows, save, trusted
from fit_split_state import HERE, OUT as MAIN, BASE, fit, predict, prepare
from issue_anchor import data
from kinematics_data import digest
from score_blend import KEYS, read
from score_split_state import SCOPES, book, comparisons
from split_field_net import StateCorrector
from split_state_data import FROZEN, assemble

OUT=HERE/"interventions"
STATE="four_native"
PARALLEL="parallel_native"
RESET="reset_retrain"
DETACH="stopped_state_gradient"
POST="same_weight_reset"


class CreditCut(StateCorrector):
    def dynamics(self,f,g,init,mode,intervention):
        assert mode=="four" and intervention=="natural"
        past=[init]
        states=[]
        for j in range(f.shape[2]):
            field=f[:,:,j]
            if len(past)==1:
                prior=past[-1]
            else:
                values=torch.stack(past,dim=2)
                weights=(values*field[:,:,None]).mean(dim=1,keepdim=True).softmax(dim=2)
                prior=(values*weights).sum(dim=2)
            state=self.advance(field,g[:,:,j],prior)
            states.append(state)
            past=[*past,state.detach()][-4:]
        return torch.stack(states,dim=2)


def stop_fit(p,y,w,schedule,path,key):
    if (path/"receipt.json").is_file():
        record=trusted(path,"train.csv")
        assert record["identity"]==key
        return
    path.mkdir(exist_ok=True)
    torch.manual_seed(FROZEN)
    model=CreditCut().cuda()
    ordinary=StateCorrector().cuda()
    ordinary.load_state_dict(model.state_dict())
    with torch.no_grad():
        idx=torch.as_tensor(schedule[0],device=y.device)
        ret=model(p,idx,STATE)
        expected=ordinary(p,idx,STATE)
        for x,b in zip(ret,expected):
            torch.testing.assert_close(x,b,rtol=0.,atol=0.)
    del ordinary
    opt=torch.optim.AdamW(model.parameters(),lr=.0008,weight_decay=.001)
    rows=[]
    begin=perf_counter()
    for t,s in enumerate(schedule,1):
        j=torch.as_tensor(s,device=y.device)
        predict_,d,z=model(p,j,STATE)
        e=(y[j]-predict_).square().mean((1,3,4))
        loss=(e.mean(1)/w[j]).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        grad=torch.nn.utils.clip_grad_norm_(model.parameters(),.8)
        init=model.observed[0].weight.grad.norm()
        query=model.encoder[0].weight.grad.norm()
        decoded=model.decoder[-1].weight.grad.norm()
        if t==1:
            assert torch.equal(predict_,p.centre[j]) and decoded>0
        if t==2:
            assert init>0 and query>0 and model.transition.weight.grad.norm()>0
        opt.step()
        stats=(loss,e.mean(),e[:,0].mean(),e[:,:5].mean(),e[:,-5:].mean(),d.square().mean(),z.var(unbiased=False),
               grad,decoded,init,query)
        rows.append([t,perf_counter()-begin,*torch.stack(stats).detach().cpu().tolist()])
        if t in STEPS:
            torch.save(model.state_dict(),path/f"step{t}.pt")
    f=pd.DataFrame(rows,columns=["step","seconds","weighted_loss","mse","first","early5","late5","increment_energy",
                                  "state_variance","gradient","decoder_gradient","initial_gradient","query_gradient"])
    assert np.isfinite(f.to_numpy()).all()
    f.to_csv(path/"train.csv",index=False)
    save(path,identity=key,parameters=sum(t.numel() for t in model.parameters()),steps=len(schedule),
         state_tensor_saved_detached=True,new_native_denoises=0,new_confirmation_opened=0)


def run(r,raw,stamp,tag):
    p,y,w,_,allowed,views,parents=prepare(r,raw,stamp,tag)
    reference=MAIN/str(FROZEN)/str(tag)
    trusted(reference/STATE,"step480.pt")
    schedule=draws(r,allowed,FROZEN)
    dst=OUT/str(FROZEN)/str(tag)
    dst.mkdir(parents=True,exist_ok=True)
    definition=dst/"definition.json"
    write(definition,dict(code=digest(Path(__file__)),protocol=digest(HERE/"STATE_INTERVENTION.md"),
                          upstream=parents,source=stamp,reference=digest(reference/"receipt.json"),tag=tag))
    key=digest(definition)
    fit(p,y,w,schedule,dst/RESET,STATE,FROZEN,key,mode="reset")
    stop_fit(p,y,w,schedule,dst/DETACH,key)
    for scope,rows,data_,issued,idx,link in views:
        identity=stamp if scope.startswith("source") else data(scope)[2]
        q,parents=assemble(rows,data_,issued,idx,identity,tag,scope)
        expected=data_["y"][idx]
        scored=[]
        for stage in STEPS:
            ck=f"step{stage}.pt"
            for arm,folder,kind in ((RESET,dst/RESET,"reset"),(DETACH,dst/DETACH,"natural"),(POST,reference/STATE,"reset")):
                v,_,_=predict(q,STATE,folder/ck,kind)
                output_rows(scored,rows.iloc[idx],arm,stage,FROZEN,v.cpu(),expected,q.centre.cpu())
        p_out=dst/scope
        p_out.mkdir(exist_ok=True)
        pd.DataFrame(scored).to_csv(p_out/"physical_leads.csv.gz",index=False,compression=GZIP)
        save(p_out,inputs=link,parents=parents,scope=scope,new_native_denoises=0,new_confirmation_opened=0)
        print(tag,scope,"paired state interventions scored",flush=True)
    save(dst,key=key,scope=tag,updates=2*len(schedule),new_native_denoises=0,new_confirmation_opened=0)


def score(scope):
    rows=[]
    for tag in (range(4) if scope.startswith("source") else ("deployment",)):
        old=read(MAIN/"42"/str(tag)/scope,"physical_leads.csv.gz")
        rows.append(old[old.arm.isin((STATE,PARALLEL,BASE))])
        rows.append(read(OUT/"42"/str(tag)/scope,"physical_leads.csv.gz"))
    raw=pd.concat(rows,ignore_index=True)
    done=book(raw,[FROZEN])
    choice={STATE:(BASE,PARALLEL,RESET,DETACH,POST),RESET:(BASE,PARALLEL),DETACH:(BASE,PARALLEL)}
    paired=comparisons(done,pd.DataFrame(columns=KEYS),checks=choice)
    p=OUT/"scores"/scope
    p.mkdir(parents=True,exist_ok=True)
    paired.to_csv(p/"paired.csv",index=False)
    save(p,scope=scope,decoder_seed=FROZEN,code=digest(Path(__file__)),new_native_denoises=0,new_confirmation_opened=0)
    print(scope)
    print(paired.query('rate=="pooled" and seed=="mean_seed" and checkpoint==480 and metric=="mse" and arm=="four_native"')[
        ["domain","reference","effect_pct","group_lo","group_hi"]].round(4).to_string(index=False),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mode",choices=("source","deployment","score"),required=True)
    a=p.parse_args()
    if a.mode=="score":
        for s in SCOPES:
            score(s)
    else:
        setup()
        r,x,s=data("source")
        for j in ("deployment",) if a.mode=="deployment" else range(4):
            run(r,x,s,j)
