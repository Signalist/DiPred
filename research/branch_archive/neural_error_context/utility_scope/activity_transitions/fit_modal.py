"""Train clock-evolution correctors from real canonical and fixed activity pairs."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from dense_hindcast import sample_scale, support_error
from episode_data import Support
from fit_local import draw_schedule
from history_basis import native_defaults
from issue_panel import HERE, load_panel
from kinematics_data import device, digest
from local_data import load_pool
from modal_model import ANCHORS, ARMS, ModalCorrector, spaces
from readout_data import FIT


OUT = HERE/"modal"
FEATURES = ("x","h","combo","native","error","y")
SEED = 42


def selected(split):
    table,cache,receipt = load_panel()
    use = np.where(table.phase.eq(split).to_numpy())[0]
    table = table.iloc[use].reset_index(drop=True)
    pool = {k:cache[k][use] for k in ("x","y","native")}
    pool["h"],pool["combo"] = (cache[r][use] for r in ("strong_state_history","ordinary_logit"))
    support = Support()
    pool["error"] = torch.cat([support_error(x,support) for x in pool["x"].split(16)])
    return table,pool,receipt


def schedule(t,a,steps,seed):
    source = draw_schedule(t,seed,source_balanced=True)
    by = {name:np.stack([pair.sort_values("stratum").index.to_numpy() for _,pair in g.groupby("pair")])
          for name,g in a.groupby("domain")}
    rng = np.random.default_rng(seed+77)
    return [(source(),np.concatenate([by[k][rng.integers(len(by[k]))] for k in sorted(by)])) for _ in range(steps)]


@torch.no_grad()
def bases(data):
    values = {}
    for i in range(0,len(data["x"]),20):
        s = slice(i,i+20)
        d = spaces(*(data[k][s] for k in ("x","h","native")))
        for k,v in d.items():
            values.setdefault(k,[]).append(v)
    return {k:torch.cat(v) for k,v in values.items()}


def weights(pool,index):
    values = torch.stack([(pool[key]-pool["y"]) for key in ("h","combo")])
    fluct = values-values.mean(3,keepdim=True)
    loss = fluct.square().mean((0,2,3,4,5)).cpu().numpy()
    by = index.assign(risk=loss).groupby(["domain","file"]).risk.mean().groupby(level=0).mean().clip(lower=2e-6)
    return by.to_dict()


def run_arm(arm,old,new,known,order,scale,learn,out,snapshot):
    torch.manual_seed(SEED)
    m = ModalCorrector(scale,arm).cuda()
    opt = torch.optim.AdamW(m.parameters(),lr=.0015,weight_decay=.0005)
    trace = []
    for step,(a,b) in enumerate(order):
        xa = [torch.cat((old[k][a],new[k][b])) for k in FEATURES]
        x,h,c,q,e,y = xa
        modal = {k:torch.cat((known[0][k][a],known[1][k][b])) for k in known[0]}
        factor = torch.cat((learn[0][a],learn[1][b]))
        with torch.autocast("cuda",dtype=torch.bfloat16):
            p,part,state = m(x,h,c,q,e,modal)
        loss = torch.stack([(p[k]-y).square().mean((1,2,3,4)) for k in ANCHORS])
        obj = (loss/factor).mean()
        if step==0:
            assert torch.equal(p["ordinary"],c) and torch.equal(p["strong_history"],h)
        opt.zero_grad(set_to_none=True)
        obj.backward()
        grad = torch.nn.utils.clip_grad_norm_(m.parameters(),3.)
        opt.step()
        with torch.no_grad():
            vector = p["ordinary"]-c
            frames = (p["ordinary"]-y).square().mean((0,1,3,4))
            trace.append(dict(step=step,loss=float(obj),mse=float(loss.mean()),first=float(frames[0]),
                              early5=float(frames[:5].mean()),late5=float(frames[-5:].mean()),
                              increment=float(vector.square().mean()),modal_energy=float(part["ordinary"].square().mean()),
                              modal_alignment=float((part["ordinary"]*(y-c)).mean()),
                              mean_drift=float(vector.mean(2).abs().max()),gradient=float(grad),
                              state_variance=float(state.float().var(dim=1).mean()),
                              recurrent_grad=float(m.decoder.weight_hh_l0.grad.norm())))
        if (step+1)%150==0:
            print(arm,step+1,round(trace[-1]["mse"],8),round(trace[-1]["modal_energy"],9),flush=True)
    events = pd.DataFrame(trace)
    assert np.isfinite(events.to_numpy()).all()
    assert events.increment.iloc[0]==0 and events.modal_energy.iloc[1]>0
    assert events.recurrent_grad.iloc[1:6].max()>0 and events.mean_drift.max()<2e-6
    path = out/f"{arm}.pt"
    torch.save(m.state_dict(),path)
    events.to_csv(out/f"{arm}_training.csv",index=False)
    path.with_suffix(".json").write_text(json.dumps(dict(
        arm=arm,seed=SEED,iterations=len(order),parameters=sum(p.numel() for p in m.parameters()),
        scale=scale,weights=digest(path),fit=digest(Path(__file__)),model=digest(HERE/"modal_model.py"),
        true_velocity_supervision_only=True,new_native_calls=0,registration=snapshot,
    ),indent=2)+"\n")


def restore(out,arm,seed=42):
    path = out/str(seed)/f"{arm}.pt"
    s = json.loads(path.with_suffix(".json").read_text())
    assert digest(path)==s["weights"] and s["model"]==digest(HERE/"modal_model.py")
    m = ModalCorrector(s["scale"],arm).cuda().eval()
    m.load_state_dict(torch.load(path,map_location="cpu"))
    return m,s


def main(a):
    device()
    native_defaults()
    old,i,identity = load_pool(FIT)
    j,new,panel = selected("fit")
    assert len(i)==2199 and len(j)==90
    cache = (bases(old),bases(new))
    scale = float(sample_scale(old["x"]).median())
    order = schedule(i,j,a.steps,SEED)
    units = weights(old,i)
    types = (torch.tensor([units[k] for k in i.domain],device="cuda",dtype=torch.float32),
             torch.tensor([units[k] for k in j.domain],device="cuda",dtype=torch.float32))
    h = hashlib.sha256()
    for u,v in order:
        h.update(u.tobytes())
        h.update(v.tobytes())
    receipt = dict(
        canonical_training=identity,activity_data=panel["cache_sha"],activity_training_windows=len(j),
        standard_training_windows=len(i),paired_draws=h.hexdigest(),fixed_loss_domain_units=units,
    )
    out = a.output/str(SEED)
    out.mkdir(parents=True,exist_ok=True)
    for arm in ARMS:
        run_arm(arm,old,new,cache,order,scale,types,out,receipt)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--steps",type=int,default=750)
    p.add_argument("--output",type=Path,default=OUT)
    main(p.parse_args())
