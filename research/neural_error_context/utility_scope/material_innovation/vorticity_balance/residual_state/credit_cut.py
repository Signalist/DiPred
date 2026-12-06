"""Matched training action that detaches newly written recurrent states only."""

from time import perf_counter

import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F

from cylinder_data import BASE
from fit_cylinder_state import SNAPSHOTS, features
from kinematics_data import digest
from sequence_model import ResidualState, UNIT, synthesize


class CutCredit(ResidualState):
    def forward(self, history, current):
        observed = F.silu(self.history(history))
        local = F.silu(self.local(current))
        all_leads = self.full_window(local.flatten(1,2))
        mem = self.initial(torch.cat((observed,all_leads),dim=1)).tanh().chunk(4,dim=1)
        latent = []
        for q in self.frame(local).unbind(2):
            z = self.evolve(torch.cat(mem,dim=1),q)
            latent.append(z)
            mem = (*mem[1:],z.detach())
        state = torch.stack(latent,dim=2)
        seen = observed.unsqueeze(2).expand_as(local)
        v = self.output(F.silu(self.decode(torch.cat((state,local,seen),dim=1))))*UNIT
        return v,state


def train_cut(bank,index,order,seed,norm,folder):
    mode="motion_support"
    torch.manual_seed(seed)
    m=CutCredit().cuda()
    x,f=features(bank,index,mode)
    probe=ResidualState().cuda()
    probe.load_state_dict(m.state_dict())
    with torch.no_grad():
        for a,b in zip(probe(x[:2],f[:2],mode),m(x[:2],f[:2])):
            assert torch.equal(a,b)
    del probe
    op=torch.optim.AdamW(m.parameters(),lr=.0015,weight_decay=.0005)
    target,base=bank["y"],bank[BASE]
    log,weights=[],{}
    start=perf_counter()
    for step,ids in enumerate(order,1):
        op.zero_grad(set_to_none=True)
        v,z=m(x[ids],f[ids])
        d=synthesize(v)
        y=base[ids]+d
        if step==1:
            assert torch.equal(y,base[ids])
        mse=(target[ids]-y).square().mean((1,3,4))
        loss=(mse.mean(1)/norm[ids]).mean()
        loss.backward()
        norm_grad=torch.nn.utils.clip_grad_norm_(m.parameters(),3.)
        latent=m.recurrent.weight.grad.norm()
        init=m.initial.weight.grad.norm()
        observation=m.history.weight.grad.norm()
        if step==4:
            assert min(latent.item(),init.item(),observation.item())>0
        op.step()
        with torch.no_grad():
            v=torch.stack((loss,mse.mean(),mse[:,0].mean(),mse[:,:5].mean(),mse[:,-5:].mean(),
                           d.square().mean(),z.var(dim=2).mean(),norm_grad,latent,init,observation)).cpu().tolist()
        assert np.isfinite(v).all()
        log.append((step,*v))
        if step in SNAPSHOTS:
            path=folder/f"{mode}_{step}.pt"
            torch.save(m.state_dict(),path)
            weights[str(step)]=digest(path)
            print("detached motion states",seed,step,"physical MSE",v[1],flush=True)
    cols=("update","loss","mse","first","early5","late5","delta_energy","variance","grad",
          "state_grad","initial_grad","input_grad")
    pd.DataFrame(log,columns=cols).to_csv(folder/f"{mode}_training.csv",index=False)
    return dict(weights=weights,params=sum(w.numel() for w in m.parameters()),zero_start=True,
                step4_gradient=dict(zip(cols[-3:],log[3][-3:])),train_seconds=perf_counter()-start,
                identical_initial_forward=True,detached_between_physical_steps=True)
