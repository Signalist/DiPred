"""Can the retrospective network fit measured parent waves on fixed source trajectories?"""
import numpy as np
import pandas as pd
import torch

from .data import ROOT
from .full_residual_smoother import Bank, MIDDLE, Network, Propagator, mse_units, pairs, score
from .full_residual_train import atomic_save
from wake_audit.evaluate import configure


def main():
    bank=Bank()
    op=Propagator.__new__(Propagator)
    op.filters=torch.load(ROOT/"weights/full_residual_smoother_operator.pt",map_location="cuda")
    fits=[]
    others=[]
    for _,g in bank.fit[bank.fit.origin_seed==42].groupby("condition"):
        first=g.sort_values(["file","origin"]).iloc[0]
        eligible=bank.new[(bank.new.file==first.file)&(abs(bank.new.origin-first.origin)>=220)]
        assert len(eligible)
        other=eligible.sort_values("origin").iloc[-1]
        fits.append(first.name)
        others.append(other.name)
    fixed=pairs(bank.rows.loc[fits])
    distant=pairs(bank.rows.loc[others])
    records=[]
    torch.manual_seed(71)
    torch.cuda.manual_seed_all(71)
    rng=np.random.default_rng(71)
    net=Network().cuda()
    opt=torch.optim.AdamW(net.parameters(),lr=.0013)
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,1200,eta_min=.00012)
    for k in range(1,1201):
        ii,jj=np.asarray(fixed)[rng.integers(len(fixed),size=24)].T
        idx,j=[torch.as_tensor(v,device="cuda") for v in (ii,jj)]
        cues=bank.cues(idx,j)
        q,_=bank.labels(idx,j)
        p=net(cues,"current")
        loss=((p-q)[...,MIDDLE].square().mean((1,2,3,4))/mse_units(cues[0])).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(),3)
        opt.step()
        sched.step()
        if k in (100,400,800,1200):
            for role,items in (("same",fixed),("different",distant)):
                frame=score(bank,op,net,"current",items,role,71)
                records.append(frame.assign(step=k))
    root=ROOT/"results"
    d=pd.concat(records,ignore_index=True)
    d.to_csv(root/"full_residual_smoother_fitcheck_records.csv.gz",index=False)
    re=d.groupby(["step","role","level","condition"])[["mse","gain"]].mean()
    eq=re.groupby(["step","role","level"]).mean()
    eq["gain_pct"]=100*eq.gain/eq.mse
    eq.to_csv(root/"full_residual_smoother_fitcheck_summary.csv")
    atomic_save(dict(model=net.state_dict(),optimizer=opt.state_dict(),schedule=sched.state_dict(),step=1200,
                     numpy=rng.bit_generator.state,cpu=torch.get_rng_state(),cuda=torch.cuda.get_rng_state_all(),
                     fit=bank.rows.loc[fits].to_dict("records"),different=bank.rows.loc[others].to_dict("records")),
                ROOT/"weights/full_residual_smoother_fitcheck.pt")
    print(eq.round(3).to_string())


if __name__=="__main__":
    configure("cuda")
    main()
