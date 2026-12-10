"""Keep a legal observed state visible at each lead in both temporal families."""

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F

from audit_coverage import write
from fit_blend import STEPS, draws
from fit_dynamic import setup
from fit_phase import GZIP, output_rows, save, trusted
from fit_split_state import HERE, BASE, OUT as ORIGINAL, prepare
from intervene_split_state import OUT as INTERVENTIONS
from issue_anchor import data
from kinematics_data import digest
from score_blend import KEYS, read
from score_split_state import SCOPES, book, comparisons
from split_field_net import StateCorrector
from split_state_data import FROZEN, assemble

OUT=HERE/"persistent_context"
ARMS={"context_parallel":"parallel","context_four":"four"}


class ContextAtEveryLead(StateCorrector):
    def forward(self,p,idx,arm):
        f=self.encoder(p.native[idx])
        g=self.summary(f)
        init=self.observed(p.initial[idx])
        current=f+init[:,:,None]
        z=self.dynamics(current,g,init,ARMS[arm],"natural")
        v=self.decoder(torch.cat((current,g,z),dim=1))
        N,C,T,H,W=v.shape
        uv=F.pixel_shuffle(v.transpose(1,2).reshape(N*T,C,H,W),4)
        delta=uv.reshape(N,T,2,4*H,4*W).transpose(1,2)*p.scale[idx]
        return p.centre[idx]+delta,delta,z


def train(p,y,w,schedule,dst,arm,signature):
    if (dst/"receipt.json").is_file():
        assert trusted(dst,"train.csv")["identity"]==signature
        return
    dst.mkdir(exist_ok=True)
    torch.manual_seed(FROZEN)
    net=ContextAtEveryLead().cuda()
    opt=torch.optim.AdamW(net.parameters(),lr=.0008,weight_decay=.001)
    begin,rows=perf_counter(),[]
    for t,j in enumerate(schedule,1):
        i=torch.as_tensor(j,device=y.device)
        v,d,z=net(p,i,arm)
        e=(v-y[i]).square().mean((1,3,4))
        l=(e.mean(1)/w[i]).mean()
        opt.zero_grad(set_to_none=True)
        l.backward()
        grad=torch.nn.utils.clip_grad_norm_(net.parameters(),.8)
        decoder=net.decoder[-1].weight.grad.norm()
        init=net.observed[0].weight.grad.norm()
        query=net.encoder[0].weight.grad.norm()
        if t==1:
            assert decoder>0 and torch.equal(v,p.centre[i])
        if t==2:
            assert init>0 and query>0 and net.transition.weight.grad.norm()>0
        opt.step()
        values=(l,e.mean(),e[:,0].mean(),e[:,:5].mean(),e[:,-5:].mean(),d.square().mean(),
                z.var(unbiased=False),grad,decoder,init,query)
        rows.append([t,perf_counter()-begin,*torch.stack(values).detach().cpu().tolist()])
        if t in STEPS:
            torch.save(net.state_dict(),dst/f"step{t}.pt")
    t=pd.DataFrame(rows,columns=["step","seconds","weighted_loss","mse","first","early5","late5","increment_energy",
                                  "state_variance","gradient","decoder_gradient","initial_gradient","query_gradient"])
    assert np.isfinite(t.to_numpy()).all()
    t.to_csv(dst/"train.csv",index=False)
    save(dst,updates=len(schedule),identity=signature,arm=arm,parameters=sum(v.numel() for v in net.parameters()),
         new_native_denoises=0,new_confirmation_opened=0)


@torch.inference_mode()
def forecast(q,arm,checkpoint):
    trusted(checkpoint.parent,checkpoint.name)
    net=ContextAtEveryLead().cuda().eval()
    net.load_state_dict(torch.load(checkpoint,weights_only=True,map_location="cpu"))
    ids=torch.arange(len(q.centre),device=q.centre.device)
    return torch.cat([net(q,j,arm)[0].cpu() for j in ids.split(16)])


def run(r,x,signature,tag):
    p,y,w,_,ids,views,source=prepare(r,x,signature,tag)
    schedule=draws(r,ids,FROZEN)
    assert not r.fold.iloc[schedule.ravel()].eq(tag).any()
    path=OUT/str(FROZEN)/str(tag)
    path.mkdir(exist_ok=True,parents=True)
    spec=path/"definition.json"
    write(spec,dict(source=signature,scope=tag,related=digest(ORIGINAL/str(FROZEN)/str(tag)/"receipt.json"),inputs=source,
                    code=digest(Path(__file__)),protocol=digest(HERE/"PERSISTENT_CONTEXT.md")))
    for arm in ARMS:
        train(p,y,w,schedule,path/arm,arm,digest(spec))
        print(tag,arm,"fitted",flush=True)
    for scope,r_,x_,fields,idx,parent in views:
        stamp=signature if scope.startswith("source") else data(scope)[2]
        q,old=assemble(r_,x_,fields,idx,stamp,tag,scope)
        raw=[]
        for step in STEPS:
            for arm in ARMS:
                v=forecast(q,arm,path/arm/f"step{step}.pt")
                output_rows(raw,r_.iloc[idx],arm,step,FROZEN,v,x_["y"][idx],q.centre.cpu())
        dest=path/scope
        dest.mkdir(exist_ok=True)
        pd.DataFrame(raw).to_csv(dest/"physical_leads.csv.gz",index=False,compression=GZIP)
        save(dest,scope=scope,inputs=parent,queries=old,new_native_denoises=0,new_confirmation_opened=0)
        print(tag,scope,"shared observed input scored",flush=True)
    save(path,key=digest(spec),scope=tag,updates=len(schedule)*len(ARMS),new_native_denoises=0,new_confirmation_opened=0)


def score(scope):
    f=[]
    for tag in range(4) if scope.startswith("source") else ("deployment",):
        for root,allowed in ((ORIGINAL,(BASE,"parallel_native","four_native")),(OUT,ARMS),
                             (INTERVENTIONS,("reset_retrain","stopped_state_gradient"))):
            bundle=read(root/"42"/str(tag)/scope,"physical_leads.csv.gz")
            f.append(bundle[bundle.arm.isin(allowed)])
    s=book(pd.concat(f,ignore_index=True),[FROZEN])
    comparisons_=comparisons(s,pd.DataFrame(columns=KEYS),
                           checks={k:(BASE,"parallel_native","four_native","context_parallel","reset_retrain") for k in ARMS})
    path=OUT/"scores"/scope
    path.mkdir(exist_ok=True,parents=True)
    comparisons_.to_csv(path/"paired.csv",index=False)
    save(path,scope=scope,seed=FROZEN,code=digest(Path(__file__)),new_native_denoises=0,new_confirmation_opened=0)
    print(scope,flush=True)
    print(comparisons_.query('rate=="pooled" and seed=="mean_seed" and checkpoint==480 and metric=="mse" and arm=="context_four"')[
        ["domain","reference","effect_pct","group_lo","group_hi"]].round(4).to_string(index=False),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mode",choices=("source","deployment","score"),required=True)
    args=p.parse_args()
    if args.mode=="score":
        for key in SCOPES:
            score(key)
    else:
        setup()
        rows,raw,stamp=data("source")
        for fold in ("deployment",) if args.mode=="deployment" else range(4):
            run(rows,raw,stamp,fold)
