"""Auxiliary identification of a two-residual state with explicit one- and two-frame anchors."""
import pandas as pd
import torch
from torch import nn
from .state import State
from .state_train import dataset
from .record import OUT,experiment
from research.temporal_residual.data import simple


class Inertia(State):
    def __init__(self):
        super().__init__("S-NR")
        self.velocity=nn.Conv2d(2,16,3,padding=1,bias=False)
        self.initial_speed=nn.Conv2d(16,2,1)

    def trajectory(self,u,e,mode,repeat=False):
        ctx,ini=self.prepare(u)
        v=self.initial_speed(self.act(ctx[:,0]))
        p=e[:,:,0] if mode in ("teacher","one","two","four") else ini[:,0]
        old=p-v
        states=[p]
        for j in range(1,20):
            if mode=="teacher":
                p=e[:,:,j-1]
                if j>=2:old=e[:,:,j-2]
            if mode=="four" and j>1 and (j-2)%4==0:
                p,old=e[:,:,j-1],e[:,:,j-2]
            v=p-old
            drive=self.velocity(torch.zeros_like(v) if repeat else v)
            q=self.skip*p+self.read(self.act(ctx[:,j]+self.state(p)+drive))
            if j==1 and mode in ("two","four"):q=e[:,:,1]
            old,p=p,q;states.append(q)
        return torch.stack(states,2),ini[:,0]


def main():
    fit=dataset("fit",simple(42));val=dataset("calibration",simple(42))
    for training,repeat in [("teacher",False),("two",False),("legal",False),("two",True)]:
        label=f"I2-{training}"+("-duplicate" if repeat else "")
        cfg=dict(seed=271,simple_seed=42,steps=1000,batch=6,lr=.001,training=training,duplicate=repeat)
        with experiment(label,"I-X-271","Does a second observed residual improve sustained autonomous propagation?",cfg) as stat:
            torch.manual_seed(271);net=Inertia().cuda()
            opt=torch.optim.AdamW(net.parameters(),lr=.001,weight_decay=.0001)
            rng=torch.Generator().manual_seed(10271)
            for i in range(1000):
                ids=torch.randint(len(fit[0]),(6,),generator=rng)
                t=fit[1][ids];p,ini=net.trajectory(fit[0][ids],t,training,repeat)
                loss=((p[:,:,1:]-t[:,:,1:]).square().mean()*19+(ini-t[:,:,0]).square().mean())/20
                opt.zero_grad();loss.backward();grad=torch.nn.utils.clip_grad_norm_(net.parameters(),2.)
                if not torch.isfinite(grad):raise FloatingPointError(i)
                opt.step()
            rows=[]
            with torch.no_grad():
                for i in range(0,len(val[0]),6):
                    x,t=val[0][i:i+6],val[1][i:i+6]
                    for mode in ("legal","one","two","four","teacher"):
                        p,_=net.trajectory(x,t,mode,repeat)
                        err=(p-t).square().mean((1,3,4))*.02**2
                        ref=t.square().mean((1,3,4))*.02**2
                        for m,a,b in zip(val[2][i:i+6],err.tolist(),ref.tolist()):
                            for j,(v,z) in enumerate(zip(a,b),1):rows.append((m["file"],m["start"],mode,j,v,z))
            dest=OUT/"oracle"/f"OFFLINE-{label}.csv.gz"
            pd.DataFrame(rows,columns="file start mode lead mse simple_mse".split()).to_csv(dest,index=False)
            torch.save(net.state_dict(),OUT/"oracle"/f"{label}.pt")
            stat["result"]=dest.name
            print(label,flush=True)


if __name__=="__main__":main()
