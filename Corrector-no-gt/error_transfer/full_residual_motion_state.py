"""Learn early-block velocity states by moving spatial features of the twenty actual observed frames."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
import torch.nn.functional as F

from flow import sha
from .data import Episodes, ROOT
from .full_residual_smoother_data import pool
from .full_residual_train import atomic_save
from wake_audit.evaluate import configure


TAG = "full_residual_motion_state"
GAPS = (0, 3, 5, 10, 20, 40, 80, 120, 160, 180)
VIEWS = ("moving", "fixed")


class Dense:
    def __init__(self, episodes):
        self.rows = episodes.rows
        self.length = np.array([r["frames"] for r in self.rows])
        self.v = torch.zeros(len(self.rows), int(self.length.max()), 2, 16, 32, device="cuda")
        for i, row in enumerate(self.rows):
            v = torch.from_numpy(episodes.arrays[row["file"]]).cuda()
            self.v[i, :v.size(1)] = pool(v[None])[0].transpose(0,1)
        re = np.array([r["re"] for r in self.rows])
        self.held = np.isin(re, np.unique(re)[2::3])
        self.train = np.flatnonzero(~self.held)
        self.prob = 1 / np.array([sum(re[self.train]==k) for k in re[self.train]])
        self.prob /= self.prob.sum()

    def sample(self, ids, start, gap):
        ids, start, gap = [torch.as_tensor(v, device="cuda", dtype=torch.long) for v in (ids, start, gap)]
        def frames(first, length):
            t = first[:,None]+torch.arange(length, device="cuda")
            return self.v[ids[:,None], t].transpose(1,2)
        return frames(start,20), frames(start+20+gap,10), gap


class MotionState(nn.Module):
    def __init__(self, view):
        super().__init__()
        self.view = view
        self.local = nn.Sequential(nn.Conv2d(10,16,3,padding=1), nn.GroupNorm(4,16), nn.SiLU(),
                                   nn.Conv2d(16,16,3,padding=1))
        self.history = nn.Sequential(nn.Conv2d(69,48,3,padding=1), nn.GroupNorm(6,48), nn.SiLU(),
                                     nn.Conv2d(48,48,3,padding=2,dilation=2), nn.SiLU(),
                                     nn.Conv2d(48,48,3,padding=4,dilation=4), nn.SiLU())
        # Four measured five-frame blocks are queried at separate locations.
        self.query = nn.Conv2d(48,12,1)
        self.decoder = nn.Sequential(nn.Conv2d(48+4*16,48,3,padding=1), nn.GroupNorm(6,48), nn.SiLU(),
                                     nn.Conv2d(48,20,3,padding=1))
        nn.init.zeros_(self.query.bias)
        nn.init.normal_(self.query.weight,std=.01)
        nn.init.normal_(self.decoder[-1].weight,std=.003)
        nn.init.zeros_(self.decoder[-1].bias)
        yy,xx = torch.meshgrid(torch.linspace(-1,1,16),torch.linspace(-1,1,32),indexing="ij")
        self.register_buffer("points", torch.stack((xx,yy),-1))
        self.register_buffer("age", torch.tensor([17.5,12.5,7.5,2.5])[None,:,None,None,None])

    def forward(self, prefix, gap, intervention=None):
        n,c,t,h,w = prefix.shape
        mu = prefix.mean(2,keepdim=True)
        unit = (prefix-mu).square().mean((1,2,3,4),keepdim=True).clamp_min(.004**2).sqrt()
        speed = prefix.square().mean((1,2,3,4),keepdim=True).clamp_min(.02**2).sqrt()
        observed = ((prefix-mu)/unit).unflatten(2,(4,5)).transpose(1,2).reshape(n*4,10,h,w)
        local = self.local(observed).unflatten(0,(n,4))
        clock = gap[:,None,None,None].to(prefix.dtype)
        ones = torch.ones_like(prefix[:,0,:1])
        ctx = self.history(torch.cat((local.flatten(1,2),mu[:,:,0]/speed[:,:,0],
                                      ones*clock/(20+clock),ones*(unit[:,:,0]/.02).log(),
                                      ones*(speed[:,:,0]/.2).log()),1))
        params = self.query(ctx).reshape(n,4,3,h,w)
        age = self.age + clock[:,None] + 5
        delta = params[:,:,:2].permute(0,1,3,4,2).tanh() * age.permute(0,1,3,4,2)
        delta = delta * prefix.new_tensor([1.4/(w-1),1.4/(h-1)])
        # The fixed view is trained separately and retains the same gated feature path.
        if self.view == "fixed" or intervention == "zero":
            delta = delta*0
        elif intervention == "reverse":
            delta = -delta
        if self.view == "fixed" or intervention == "zero":
            queried = local
        else:
            coordinates = (self.points[None,None]+delta).flatten(0,1)
            queried = F.grid_sample(local.flatten(0,1), coordinates, padding_mode="zeros",
                                    align_corners=True, mode="bilinear").unflatten(0,(n,4))
        weighted = queried*params[:,:,2:3].sigmoid()
        estimate = self.decoder(torch.cat((ctx, weighted.flatten(1,2)),1)).unflatten(1,(2,10))
        shift = delta.detach()*prefix.new_tensor([(w-1)/2,(h-1)/2])
        return mu+unit*estimate, shift.square().sum(-1).mean((1,2,3)).sqrt()


def path(view,seed):
    return ROOT/"weights"/f"{TAG}_{view}_{seed}.pt"


@torch.inference_mode()
def evaluate(model,bank,seed):
    rows = []
    for i, info in enumerate(bank.rows):
        starts = np.linspace(0, bank.length[i]-210, 16).astype(int)
        for g in (0,5,10,20,40,80,160):
            x,y,gap = bank.sample(np.full_like(starts,i),starts,np.full_like(starts,g))
            for action in (("normal","zero","reverse") if model.view=="moving" else ("normal",)):
                pred,offset = model(x,gap,action)
                actual = y-x.mean(2,keepdim=True)
                delta = pred-x.mean(2,keepdim=True)
                for kind, transform in (("wave", lambda v:v-v.mean(2,keepdim=True)),("mean", lambda v:v.mean(2))):
                    a,b = transform(actual),transform(delta)
                    values = [z.flatten(1).mean(1) for z in (a.square(), (a-b).square(), a*b, b.square())]+[offset]
                    for start,metrics in zip(starts,torch.stack(values,1).tolist()):
                        rows.append(dict(seed=seed,view=model.view,action=action,role="held" if bank.held[i] else "fit",
                                         condition=info["re"],file=info["file"],origin=start,gap=g,component=kind,
                                         **dict(zip(("reference","mse","dot","power","rms_shift_cells"),metrics))))
    d = pd.DataFrame(rows)
    keys = ["view","action","role","gap","component"]
    values = ["mse","reference","rms_shift_cells"]
    re = d.groupby(keys+["condition","file"])[values].mean().groupby(keys+["condition"]).mean()
    eq = re.groupby(keys).mean().assign(condition="equal_Re").set_index("condition", append=True)
    s = pd.concat((re,eq)).reset_index()
    s["skill_pct"] = 100*(1-s.mse/s.reference)
    name = path(model.view,seed).stem
    d.to_csv(ROOT/"results"/(name+"_records.csv.gz"),index=False)
    s.to_csv(ROOT/"results"/(name+"_summary.csv"),index=False)
    print(name,s.query('role=="held" and condition=="equal_Re" and action=="normal"').pivot(
              index="gap",columns="component",values="skill_pct").round(2).to_string(),flush=True)


def fit(bank,view,seed,steps):
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    model = MotionState(view).cuda()
    opt = torch.optim.AdamW(model.parameters(),lr=.0012,weight_decay=.001)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt,steps,eta_min=.00008)
    cfg = dict(view=view,seed=seed,steps=steps,batch=20,code=sha(Path(__file__)),gaps=GAPS,
               train=[bank.rows[i]["file"] for i in bank.train])
    dest = path(view,seed)
    state = dest.with_name(dest.stem+"_resume.pt")
    first, curve = 0,[]
    if state.exists():
        ck = torch.load(state,map_location="cpu")
        assert ck["config"]==cfg
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["optimizer"])
        sched.load_state_dict(ck["schedule"])
        rng.bit_generator.state = ck["numpy"]
        torch.set_rng_state(ck["cpu"])
        torch.cuda.set_rng_state_all(ck["cuda"])
        first,curve = ck["step"],ck["curve"]
    for step in range(first+1,steps+1):
        ids = rng.choice(bank.train,cfg["batch"],p=bank.prob)
        gaps = rng.choice(GAPS,len(ids),p=[.16,.08,.10,.13,.14,.10,.10,.07,.07,.05])
        starts = (rng.random(len(ids))*(bank.length[ids]-30-gaps+1)).astype(int)
        x,y,gap = bank.sample(ids,starts,gaps)
        pred,_ = model(x,gap)
        error = pred-y
        units = (x-x.mean(2,keepdim=True)).square().mean((1,2,3,4)).clamp_min(.004**2)
        mean = error.mean(2,keepdim=True)
        mean_loss = (mean.square().flatten(1).mean(1)/units).mean()
        wave_loss = ((error-mean).square().flatten(1).mean(1)/units).mean()
        loss = .35*mean_loss+wave_loss
        opt.zero_grad(set_to_none=True)
        loss.backward()
        grad = float(torch.nn.utils.clip_grad_norm_(model.parameters(),2.))
        if not np.isfinite(grad):
            raise FloatingPointError(step)
        opt.step()
        sched.step()
        curve.append((step,float(mean_loss.detach()),float(wave_loss.detach()),grad))
        if step%300==0 or step==steps:
            atomic_save(dict(config=cfg,model=model.state_dict(),optimizer=opt.state_dict(),schedule=sched.state_dict(),
                             step=step,curve=curve,numpy=rng.bit_generator.state,cpu=torch.get_rng_state(),
                             cuda=torch.cuda.get_rng_state_all()),state)
    atomic_save(dict(model=model.state_dict(),config=cfg),dest)
    pd.DataFrame(curve,columns=["step","mean_loss","wave_loss","gradient"]).to_csv(
                  ROOT/"results"/(dest.stem+"_curve.csv"),index=False)
    evaluate(model.eval(),bank,seed)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--seeds",type=int,nargs="+",default=[42,7])
    parser.add_argument("--views",nargs="+",choices=VIEWS,default=list(VIEWS))
    parser.add_argument("--steps",type=int,default=1200)
    args=parser.parse_args()
    configure("cuda")
    bank=Dense(Episodes("dipred","fit"))
    for seed in args.seeds:
        for view in args.views:
            fit(bank,view,seed,args.steps)
