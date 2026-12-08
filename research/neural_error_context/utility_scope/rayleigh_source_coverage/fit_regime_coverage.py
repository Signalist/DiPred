"""Train source-coverage interventions with exactly paired draw schedules."""

from coverage_design import HERE, OUT as REGISTERED, PHYSICAL

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from audit_coverage import write
from context_data import MOTION, SIGNED, load_groups
from fit_crossfit import POINT, STRICT, final_pair
from fit_dynamic import setup
from fit_parity import ROOT as PARITY_ROOT, parity_pack, replay_model
from fit_phase import GZIP, output_rows, save, training, trusted
from kinematics_data import digest
from phase_corrector import PhaseHead, predict
from phase_regime_data import REFERENCES
from strict_motion import motion_only

STAGES = (120,240,480)
STATE_ARMS = (SIGNED,MOTION)
BLEND_PARTS = ("native","strict_history","simple_refit","strong_direct","prior_final")
PARITY = PARITY_ROOT/"parity"/"odd_aligned"


def measured_slots(rows,steps,seed):
    d = rows[rows.domain.eq("source")]
    index = {key:v.index.to_numpy() for key,v in d.groupby("file")}
    rng = np.random.default_rng(seed+120987)
    return np.asarray([[rng.choice(index[key]) for key in rng.choice(sorted(index),4,replace=False)]
                       for _ in range(steps)])


def physical_draws(core,table,measured,seed):
    rng = np.random.default_rng(seed+3609)
    original = {key:v.index.to_numpy() for key,v in core.groupby("file")}
    base = np.asarray([[rng.choice(original[k]) for k in rng.choice(sorted(original),3,replace=False)]
                      for _ in measured])
    ids = np.concatenate([rng.permutation(len(table)) for _ in range((len(measured)-1)//len(table)+1)])[:len(measured)]
    a,b = (table[k].to_numpy()[ids,None] for k in ("case_a","case_b"))
    paired = np.concatenate((measured,base,a),axis=1),np.concatenate((measured,base,b),axis=1)
    assert np.array_equal(paired[0][:,:7],paired[1][:,:7])
    return paired


def activity_draws(table,measured,seed):
    rng = np.random.default_rng(seed+96213)
    files = {name:g.index.to_numpy() for name,g in table.groupby("file")}
    rows = np.asarray([[rng.choice(files[name]) for name in rng.choice(sorted(files),4,replace=False)]
                      for _ in measured])
    return tuple(np.c_[measured,table[k].to_numpy()[rows]] for k in ("case_a","case_b"))


def schedules(src,steps,seed):
    trusted(REGISTERED,"source_clock.csv")
    clocks = pd.read_csv(REGISTERED/"source_clock.csv").set_index("source_index")
    registered = src.loc[clocks.index]
    assert clocks.input_sha256.tolist()==registered.input_sha256.tolist()
    names = src.file.to_numpy()
    measured = measured_slots(src,steps,seed)
    for tag,ra,rb,_ in PHYSICAL:
        trusted(REGISTERED,f"{tag}.csv")
        table = pd.read_csv(REGISTERED/f"{tag}.csv")
        core = clocks[~clocks.rayleigh.isin((ra,rb))]
        a,b = physical_draws(core,table,measured,seed)
        assert all(len(set(names[r]))==8 for d in (a,b) for r in d)
        yield tag,("A","B"),(a,b)
    trusted(REGISTERED,"within_file_activity.csv")
    table = pd.read_csv(REGISTERED/"within_file_activity.csv")
    a,b = activity_draws(table,measured,seed)
    assert np.array_equal(names[a],names[b])
    assert np.array_equal(src.origin.to_numpy()[a],src.origin.to_numpy()[b])
    assert all(len(set(names[r]))==8 for d in (a,b) for r in d)
    yield "activity",("high","low"),(a,b)


def load_source_model(folder,shape,step):
    name = f"step{step}.pt"
    trusted(folder,name)
    net = PhaseHead(shape).cuda().eval()
    net.load_state_dict(torch.load(folder/name,map_location="cpu",weights_only=True))
    return net


@torch.inference_mode()
def moments(data,anchor,scale):
    base,y = data[anchor].cuda(),data["y"].cuda()
    scale = scale.to(dtype=torch.float64)
    g,z = [],[]
    for ids in torch.arange(len(base),device=base.device).split(20):
        d = torch.stack([data[k][ids.cpu()].cuda()-base[ids] for k in BLEND_PARTS],dim=1).flatten(2).double()
        target = (y[ids]-base[ids]).flatten(1).double()
        factor = scale[ids]*target.shape[1]
        g.append((d@d.transpose(1,2))/factor[:,None,None])
        z.append((d@target[:,:,None])[:,:,0]/factor[:,None])
    return torch.cat(g),torch.cat(z)


def coarse_blend(g,z,draw,step):
    weights = torch.as_tensor(np.bincount(draw[:step].ravel(),minlength=len(g)),device=g.device,dtype=g.dtype)
    cov = (weights[:,None,None]*g).mean(0)
    target = (weights[:,None]*z).mean(0)
    pen = cov.diag().mean().clamp_min(1e-16)*.015
    return torch.linalg.solve(cov+pen*torch.eye(len(BLEND_PARTS),device=g.device),target).cpu().numpy()


def predict_blend(data,anchor,q):
    base = data[anchor]
    p = torch.stack([data[k]-base for k in BLEND_PARTS],dim=1)
    return base+(p*p.new_tensor(q)[None,:,None,None,None,None]).sum(1)


def run(seed,smoke):
    (src,data),groups,fixed,identity = load_groups(with_shear=not smoke)
    out = HERE/(f"smoke_{seed}" if smoke else f"fits_{seed}")
    out.mkdir(exist_ok=True)
    schedule = list(schedules(src,8 if smoke else STAGES[-1],seed))
    if smoke:
        schedule = schedule[:1]
    anchor = fixed["anchor"]
    receiver = motion_only(data,src,anchor)
    t = data["y"].cuda()
    weight = t.new_tensor([fixed["fixed_risk"][d] for d in src.domain])
    stages = () if smoke else STAGES
    design = out/"definition.json"
    write(design,dict(code={f:digest(HERE/f) for f in ("fit_regime_coverage.py","PROTOCOL.md","coverage_design.py")},
                      registered=digest(REGISTERED/"receipt.json"),seed=seed,data=identity,anchor=anchor,
                      state_arms=STATE_ARMS,stages=stages,fits=[k for k,s,d in schedule],curves_cached=True))
    cache,groupspec,trace,base_trace,raw,coef = [],{},[],[],[],[]
    if stages:
        gram,dot = moments(data,anchor,weight)
        for rows,values in groups:
            x = motion_only(values,rows,anchor)
            parity = parity_pack(rows,values,anchor)
            s,m = final_pair(x,42)
            q,_ = replay_model(PARITY,parity,"odd_aligned",480)
            extra = dict(frozen_point=values[anchor],prior_aligned=s,prior_motion=m,prior_odd=q)
            for k,p in {**{ref:values[ref] for ref in REFERENCES},**extra}.items():
                output_rows(base_trace,rows,k,0,seed,p,values["y"],values[anchor])
            cache.append((rows,values,x))
    for key,sides,draws in schedule:
        for name,batch in zip(sides,draws):
            for step,p in enumerate(batch,1):
                trace.extend(dict(experiment=key,side=name,step=step,slot=k,source_index=i)
                             for k,i in enumerate(p))
            root = out/f"{key}_{name}"
            root.mkdir(exist_ok=True)
            for arm in STATE_ARMS:
                f = root/arm
                training(f,receiver,t,weight,batch,arm,seed,digest(design),stages)
                groupspec[f"{key}/{name}/{arm}"] = digest(f/"receipt.json")
                print(f"{key}/{name}/{arm}: {len(batch)} matched updates",flush=True)
                for stage in stages:
                    net = load_source_model(f,receiver.shared.shape[1],stage)
                    for rows,values,x in cache:
                        p = predict(net,x,arm).cpu()
                        output_rows(raw,rows.assign(experiment=key,side=name),arm,stage,seed,p,values["y"],values[anchor])
            for stage in stages:
                coeff = coarse_blend(gram,dot,batch,stage)
                coef.append(dict(experiment=key,side=name,stage=stage,**dict(zip(BLEND_PARTS,coeff))))
                for rows,values,x in cache:
                    p = predict_blend(values,anchor,coeff)
                    output_rows(raw,rows.assign(experiment=key,side=name),"batch_blend",stage,seed,p,values["y"],values[anchor])
    pd.DataFrame(trace).to_csv(out/"draws.csv.gz",index=False,compression=GZIP)
    if stages:
        pd.DataFrame(base_trace).to_csv(out/"references.csv.gz",index=False,compression=GZIP)
        pd.DataFrame(raw).to_csv(out/"physical_leads.csv.gz",index=False,compression=GZIP)
        pd.DataFrame(coef).to_csv(out/"blend_coefficients.csv",index=False)
    save(out,definition=digest(design),fits=groupspec,updates=sum(len(d)*len(s)*len(STATE_ARMS)
         for _,s,(d,_) in schedule),new_native_denoises=0,new_confirmation_opened=0)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed",type=int,choices=(42,7,109),default=42)
    p.add_argument("--smoke",action="store_true")
    a = p.parse_args()
    setup()
    run(a.seed,a.smoke)
