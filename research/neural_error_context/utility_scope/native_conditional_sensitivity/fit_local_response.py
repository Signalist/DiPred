"""Train matched neural local actions on actual conditional-response directions."""

from native_jvp import RESPONSES, centered

import argparse
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F

from analyze_alignment import render
from cache_sensitivity import HERE, roster
from context_data import CASE, SEEDS, rng_weights
from dynamic_corrector import RECEIVER_PATH, package
from fit_dynamic import setup
from fit_phase import GZIP, output_rows, points, save, trusted
from kinematics_data import digest
from local_geometry import LEADS, TILE_H, TILE_W, assemble, gain, gain_basis
from phase_regime_data import order
from score_context import GROUP, METRICS, comparisons
from score_sensitivity import REFERENCES, coefficient, match

STAGES = (120,240,480)
DISPLAY = {"native":"Native","frozen_receiver":"Frozen signed point","simple_refit":"SimpleRes",
           "signed":"Learned signed","scrambled":"Learned shuffled","motion":"Learned motion",
           "first_stage":"Learned first stage","clean_revision":"Learned clean revision"}


@dataclass
class Window:
    rows: pd.DataFrame
    base: torch.Tensor
    target: torch.Tensor
    legal: dict
    common: torch.Tensor
    axes: torch.Tensor
    scale: torch.Tensor
    risks: torch.Tensor


class Action(nn.Module):
    def __init__(self,width,center,scale):
        super().__init__()
        self.register_buffer("center",center)
        self.register_buffer("scale",scale)
        self.map = nn.Sequential(nn.Linear(width,24),nn.SiLU(),nn.Linear(24,16),nn.SiLU(),nn.Linear(16,1))
        nn.init.zeros_(self.map[-1].weight)
        nn.init.zeros_(self.map[-1].bias)

    def forward(self,f):
        return 2*self.map((f-self.center)/self.scale).squeeze(-1).tanh()


def avg(x):
    return F.avg_pool3d(x,(LEADS,TILE_H,TILE_W)).permute(0,3,4,2,1).contiguous()


@torch.inference_mode()
def make_window(rows,values,fixed):
    pack = package(rows,{k:v for k,v in values.items() if k!="y"},fixed["anchor"])
    p = pack.base.cuda()
    by = F.avg_pool3d(pack.issued,(LEADS,TILE_H//4,TILE_W//4)).permute(0,3,4,2,1).contiguous()
    expected = tuple(by.shape[1:4])
    assert expected==(4,4,4)
    n,h = (values[k].to(p) for k in ("native","strict_history"))
    delta = p-torch.cat((p[:,:,:1],p[:,:,:-1]),dim=2)
    seen = pack.support.asinh().square().mean(2,keepdim=True).sqrt()
    context = F.avg_pool2d(seen[:,:,0],(TILE_H//4,TILE_W//4)).permute(0,2,3,1)
    by = torch.cat((by,context[:,:,:,None].expand(-1,-1,-1,4,-1)),dim=-1)
    acts = torch.stack((n-p,h-p,centered(p),delta),dim=-1)
    y = values["y"].to(p)
    return Window(rows,p,y,{k:v for k,v in values.items() if k in REFERENCES},by,acts,pack.scale,
                  p.new_tensor([fixed["fixed_risk"].get(k,1.) for k in rows.domain]))


@torch.no_grad()
def representation(w,d):
    q = avg(d.square()).mean(-1,keepdim=True)
    strength = q.clamp_min(1e-16).sqrt()
    sample = w.scale[:,0,0,0,0][:,None,None,None,None]
    own = torch.cat(((avg(d)/sample).asinh(),(strength/sample).asinh()),dim=-1)
    pair = []
    for v in w.axes.unbind(-1):
        s = avg(v.square()).mean(-1,keepdim=True)
        pair.append(avg(d*v).mean(-1,keepdim=True)/(q*s).clamp_min(1e-24).sqrt())
    out = torch.cat((w.common,own,*pair),dim=-1)
    assert out.isfinite().all()
    return out


def trained_model(x,tape,truth,draw,folder,stages,seed,stamp):
    if (folder/"receipt.json").is_file() and all((folder/f"step{s}.pt").is_file() for s in stages):
        q = trusted(folder,"train.csv")
        assert q["definition"]==stamp
        return
    folder.mkdir(exist_ok=True)
    g,a,delta = tape
    center = x.mean((0,1,2,3))
    norm = x.std((0,1,2,3),unbiased=False).clamp_min(.03)
    torch.manual_seed(seed)
    m = Action(x.shape[-1],center,norm).cuda()
    parameters = sum(p.numel() for p in m.parameters())
    opt = torch.optim.AdamW(m.parameters(),lr=.001,weight_decay=.001)
    start = perf_counter()
    logs = []
    for step,ids in enumerate(draw,1):
        ii = torch.as_tensor(ids,device=x.device)
        delta_hat = m(x[ii])
        net,alignment,power = gain(g[ii],a[ii],delta_hat)
        phys = truth[ii]-net
        loss = (phys/delta[ii]).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        length = torch.nn.utils.clip_grad_norm_(m.parameters(),.7)
        head = m.map[-1].weight.grad.norm()
        internal = m.map[0].weight.grad.norm()
        if step==1:
            assert torch.count_nonzero(delta_hat)==0 and head>0
        if step==2:
            assert internal>0
        opt.step()
        raw = (loss,phys.mean(),alignment.mean(),power.mean(),delta_hat.square().mean(),length,head,internal)
        logs.append([step,perf_counter()-start,*torch.stack(raw).detach().cpu().tolist()])
        if step in stages:
            torch.save(m.state_dict(),folder/f"step{step}.pt")
    columns = ("step","seconds","objective","mse","alignment","energy","coef_square","gradient","head_grad","context_grad")
    tbl = pd.DataFrame(logs,columns=columns)
    assert np.isfinite(tbl.to_numpy()).all()
    tbl.to_csv(folder/"train.csv",index=False)
    save(folder,definition=stamp,seed=seed,trainable_parameters=parameters,windows_presented=draw.size,
         unique_windows=len(np.unique(draw)),updates=len(draw),new_native_denoises=0)


@torch.inference_mode()
def restore(path):
    trusted(path.parent,path.name)
    w = torch.load(path,map_location="cpu",weights_only=True)
    model = Action(len(w["center"]),w["center"],w["scale"])
    model.load_state_dict(w)
    return model.cuda().eval()


def run(seed,profile,limit):
    path = HERE/profile
    state = trusted(path,"response.pt")
    drive = torch.load(path/"response.pt",map_location="cpu",weights_only=True)
    groups,fixed,identities = roster(profile)
    trace = pd.read_csv(path/"inputs.csv.gz")
    assert [sha for q,v in groups for sha in q.input_sha256]==trace.input_sha256.tolist()
    targetdir = HERE/f"learned_{profile}_{seed}_{limit}"
    targetdir.mkdir(exist_ok=True)
    stages = tuple(s for s in STAGES if s<=limit)
    draws = order(groups[0][0],limit,seed)
    spec = targetdir/"plan.json"
    from audit_coverage import write
    write(spec,dict(data=identities,cache=digest(path/"receipt.json"),receiver=digest(RECEIVER_PATH/"receipt.json"),
                    seed=seed,steps=list(stages),arms=RESPONSES,
                    codes={p:digest(HERE/p) for p in ("LEARNED_RESPONSE.md","fit_local_response.py","local_geometry.py")}))
    pd.DataFrame(draws).stack().reset_index(name="source_index").to_csv(targetdir/"draws.csv.gz",index=False,compression=GZIP)
    pack = [make_window(rows,v,fixed) for rows,v in groups]
    assert pack[0].rows.phase.eq("fit").all() and all(q.rows.phase.eq("development").all() for q in pack[1:])
    physical,stamps = [],{}
    cursor = 0
    for w in pack:
        if cursor:
            ref,y = w.base.cpu(),w.target.cpu()
            output_rows(physical,w.rows,"frozen_receiver",0,seed,ref,y,ref)
            for key,baseline in w.legal.items():
                output_rows(physical,w.rows,key,0,seed,baseline,y,ref)
        cursor += len(w.rows)
    constants = {}
    for arm in RESPONSES:
        offset = 0
        for w in pack:
            sl = slice(offset,offset+len(w.rows))
            pair = {"signed":drive["signed"][sl],arm:drive[arm][sl]}
            d = match(pair)[arm].cuda().float()
            x = representation(w,d)
            y = w.target
            e = y-w.base
            if offset==0:
                g,a = gain_basis(d,e)
                train = (g,a,w.risks)
                trained_model(x,train,e.square().mean((1,2,3,4)),draws,targetdir/arm,stages,seed=seed,stamp=digest(spec))
                stamps[arm] = digest(targetdir/arm/"receipt.json")
                weights = y.new_tensor(rng_weights(w.rows))/w.risks
                constants[arm] = coefficient(weights,(d*e).mean((1,2,3,4)),d.square().mean((1,2,3,4)))
                print(f"{arm}: {limit} matched source updates",flush=True)
            else:
                with torch.inference_mode():
                    pred = w.base+constants[arm]*d
                    output_rows(physical,w.rows,"fixed_"+arm,0,seed,pred.cpu(),y.cpu(),w.base.cpu())
                    for s in stages:
                        net = restore(targetdir/arm/f"step{s}.pt")
                        bias = assemble(d,net(x))
                        pred = w.base+bias
                        torch.testing.assert_close(w.base.mean(2),pred.mean(2),rtol=2e-5,atol=1e-7)
                        output_rows(physical,w.rows,arm,s,seed,pred.cpu(),y.cpu(),w.base.cpu())
            offset += len(w.rows)
    assert offset==state["actual_inputs"]
    raw = pd.DataFrame(physical)
    raw.to_csv(targetdir/"physical_leads.csv.gz",index=False,compression=GZIP)
    save(targetdir,definition=digest(spec),fits=stamps,receiver=digest(RECEIVER_PATH/"receipt.json"),
         source_coefficients=constants,new_native_denoises=0,new_confirmation_opened=0)


def summarize(folders,out):
    out.mkdir(exist_ok=True)
    data = []
    for p in folders:
        trusted(p,"physical_leads.csv.gz")
        data.append(pd.read_csv(p/"physical_leads.csv.gz",low_memory=False))
    raw = pd.concat(data,ignore_index=True)
    check = raw.groupby([*GROUP,"arm","file","member","origin","role","seed","checkpoint"]).lead.agg(
        ["size","min","max","nunique"])
    assert check.eq({"size":20,"min":1,"max":20,"nunique":20}).all().all()
    q = points(raw)
    pairs,summaries,times = [],[],[]
    if len(folders)>1:
        q = pd.concat((q.assign(seed=q.seed.astype(str)),q.assign(seed="mean_seed")),ignore_index=True)
    present = [s for s in STAGES if s in raw.checkpoint.unique()]
    for step in present:
        sub = q[q.checkpoint.isin((0,step))]
        compare = comparisons(sub,METRICS,RESPONSES,("frozen_receiver",*REFERENCES,*RESPONSES,
                               *("fixed_"+k for k in RESPONSES)),[*GROUP,"seed"])
        pairs.append(compare.assign(checkpoint=step))
        v = sub.groupby([*GROUP,"arm","seed","file"])[METRICS].mean()
        summaries.append(v.groupby(level=[*GROUP,"arm","seed"]).mean().reset_index().assign(checkpoint=step))
        key = [*GROUP,"arm","lead"]
        a = raw[raw.checkpoint.isin((0,step))].groupby([*key,"file"]).mse.mean().groupby(level=key).mean()
        times.append(a.rename("mse").reset_index().assign(checkpoint=step))
        for keyval,d in a.groupby(level=GROUP):
            table = d.droplevel(GROUP).unstack("arm")
            name,panel,rate = keyval
            assert table.index.tolist()==list(range(1,21)) and set(DISPLAY)<=set(table)
            render(table,DISPLAY,out/f"{name}_{panel}_r{rate}_step{step}")
    pd.concat(pairs,ignore_index=True).to_csv(out/"paired.csv",index=False)
    pd.concat(summaries,ignore_index=True).to_csv(out/"absolute.csv",index=False)
    pd.concat(times,ignore_index=True).to_csv(out/"curves.csv",index=False)
    save(out,code=digest(Path(__file__)),fits={k.name:digest(k/"receipt.json") for k in folders},
         no_held_selection=True,new_native_denoises=0,new_confirmation_opened=0)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed",type=int,choices=SEEDS,default=42)
    p.add_argument("--profile",choices=("screen","full"),default="full")
    p.add_argument("--budget",type=int,choices=STAGES,default=STAGES[-1])
    p.add_argument("--summarize",type=Path,nargs="+")
    p.add_argument("--output",type=Path,default=HERE/"learned_scores")
    a = p.parse_args()
    setup()
    if a.summarize:
        summarize(a.summarize,a.output)
    else:
        run(a.seed,a.profile,a.budget)
