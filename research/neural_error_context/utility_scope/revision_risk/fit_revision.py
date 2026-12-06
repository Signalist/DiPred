"""Fit paired risk readouts along with the supervised twenty-frame correction."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F

from fit_local import draw_schedule
from history_basis import native_defaults
from kinematics_data import device, digest
from local_data import load_pool, sample_scale
from readout_data import FIT
from revision_data import HERE, load_roles
from revision_model import ANCHORS, ARMS, RevisionCorrector, tile_average


SCREEN = HERE / "screen"
SPECIAL = ("x","y","strong_state_history","ordinary_logit","native")
RISK_WEIGHT = .15
REGULAR = ("x","h","combo","native","y")
SPECIAL_KEYS = ("x","strong_state_history","ordinary_logit","native","y")


@torch.no_grad()
def targets(data, index, scale):
    h,c,y = (data[k] for k in ("strong_state_history","ordinary_logit","y"))
    chosen, aligned, same, valid = [], [], [], []
    for _, group in index.groupby(["role","domain","file"],sort=False):
        k0, k4, k8 = group.sort_values("shift").index
        for k, shift in ((k4,4),(k8,8)):
            n = 20-shift
            assert torch.equal(y[k0,:,shift:],y[k,:,:n])
            earlier = (c[k0]-h[k0])[:,shift:]
            carried = h[k,:,:n]+earlier
            signed_delta = (y[k,:,:n]-carried).square()-(y[k,:,:n]-c[k,:,:n]).square()
            point_delta = (y[k,:,:n]-h[k,:,:n]).square()-(y[k,:,:n]-c[k,:,:n]).square()
            label = [tile_average(d.mean(0)[None,None]).div(scale**2).asinh() for d in (signed_delta,point_delta)]
            aligned.append(F.pad(label[0],(0,0,0,0,0,shift)))
            same.append(F.pad(label[1],(0,0,0,0,0,shift)))
            valid.append(torch.arange(20,device=y.device)<n)
            chosen.append(k)
    rows = index.loc[chosen].reset_index(drop=True)
    a,p,m = torch.cat(aligned),torch.cat(same),torch.stack(valid)
    # Match label-donor activity within acquisition domain and origin shift.
    roles = rows.groupby(["domain","shift"]).indices
    activity = data["x"][chosen].diff(dim=2).square().mean((1,2,3,4)).cpu().numpy()
    donors = np.arange(len(chosen))
    for block in roles.values():
        ordered = block[np.argsort(activity[block],kind="stable")]
        donors[ordered] = np.roll(ordered,1)
    assert np.all(rows.file.to_numpy()!=rows.file.to_numpy()[donors])
    return chosen, rows, {"aligned_revision":a,"donor_revision":a[donors],"same_issue":p,"mask":m}, donors


def schedule(table, later, seed, steps):
    reg = draw_schedule(table,seed,source_balanced=True)
    rg = np.random.default_rng(seed+167)
    measure = np.flatnonzero(later.domain.eq("source"))
    simulate = np.flatnonzero(~later.domain.eq("source"))
    return [(reg(),np.concatenate((rg.choice(measure,2,replace=False),rg.choice(simulate,2,replace=False))))
            for _ in range(steps)]


def train_arm(out, arm, all_data, examples, plan, targets_, seed, scale, identity):
    torch.manual_seed(seed)
    model = RevisionCorrector(scale).cuda()
    opt = torch.optim.AdamW(model.parameters(),lr=.0015,weight_decay=.0005)
    rows, h = [], hashlib.sha256()
    for step,(ordinary,special) in enumerate(plan):
        h.update(ordinary.tobytes())
        h.update(special.tobytes())
        batch = [torch.cat((all_data[a][ordinary],examples[b][special])) for a,b in zip(REGULAR,SPECIAL_KEYS)]
        x,hist,combo,q,y = batch
        with torch.autocast("cuda",dtype=torch.bfloat16):
            forecast,aux,z = model(x,hist,combo,q)
        parts = torch.stack([(forecast[n]-y).square().mean((0,1,3,4)) for n in ANCHORS])
        loss = parts.mean()/scale**2
        if arm=="point":
            auxiliary = loss.new_zeros(())
        else:
            utility = aux["ordinary"][len(ordinary):]
            real = targets_[arm][special]
            mask = targets_["mask"][special][:,None,:,None,None]
            auxiliary = (F.smooth_l1_loss(utility,real,reduction="none")*mask).sum()/(mask.sum()*32)
        if step==0:
            assert torch.equal(forecast["ordinary"],combo) and torch.equal(forecast["strong_history"],hist)
        opt.zero_grad(set_to_none=True)
        (loss+RISK_WEIGHT*auxiliary).backward()
        gradient = torch.nn.utils.clip_grad_norm_(model.parameters(),3.)
        opt.step()
        with torch.no_grad():
            inc = forecast["ordinary"]-combo
            rows.append(dict(step=step,loss=float(loss),aux=float(auxiliary),gradient=float(gradient),
                             mse=float(parts.mean()),history_mse=float(parts[0].mean()),ordinary_mse=float(parts[1].mean()),
                             first=float(parts[:,0].mean()),early5=float(parts[:,:5].mean()),late5=float(parts[:,-5:].mean()),
                             correction_energy=float(inc.square().mean()),alignment=float((inc*(y-combo)).mean()),
                             state_variance=float(z.float().var(dim=1).mean()),query_gradient=float(model.query.weight.grad.norm())))
        if (step+1)%150==0:
            print(arm,seed,step+1,round(rows[-1]["mse"],8),round(rows[-1]["aux"],5),flush=True)
    frame = pd.DataFrame(rows)
    assert np.isfinite(frame.to_numpy()).all()
    assert frame.correction_energy.iloc[0]==0 and frame.correction_energy.iloc[1]>0
    assert frame.query_gradient.iloc[1:6].max()>0
    dest = out/f"{arm}.pt"
    torch.save(model.state_dict(),dest)
    frame.to_csv(out/f"{arm}_training.csv",index=False)
    dest.with_suffix(".json").write_text(json.dumps(dict(
        code=digest(Path(__file__)),model=digest(HERE/"revision_model.py"),weights=digest(dest),
        seed=seed,arm=arm,updates=len(plan),draw_hash=h.hexdigest(),velocity_scale=scale,
        parameters=sum(p.numel() for p in model.parameters()),aux_coefficient=RISK_WEIGHT if arm!="point" else 0.,
        training_cache=identity,selected_on_dev=False,new_native_calls=0,
    ),indent=2)+"\n")


def restore(root,seed,arm):
    path = root/str(seed)/f"{arm}.pt"
    receipt = json.loads(path.with_suffix(".json").read_text())
    assert receipt["weights"]==digest(path) and receipt["model"]==digest(HERE/"revision_model.py")
    net = RevisionCorrector(receipt["velocity_scale"]).cuda().eval()
    net.load_state_dict(torch.load(path,map_location="cpu"))
    return net,receipt


def main(a):
    device()
    native_defaults()
    historic,table,standard = load_pool(FIT)
    pairs,rows,new = load_roles(("fit","sim_fit"),SPECIAL)
    scale = float(sample_scale(historic["x"]).median())
    index,later,labels,donor = targets(pairs,rows,scale)
    assert len(index)==158 and len(table)==2199
    examples = {k:v[index] for k,v in pairs.items()}
    plan = schedule(table,later,a.seed,a.steps)
    folder = a.output/str(a.seed)
    folder.mkdir(parents=True,exist_ok=True)
    receipt = dict(ordinary=standard,staggered={k:v["cache_sha"] for k,v in new.items()},
                   ordinary_windows=len(table),later_training_windows=len(index),
                   paired_original_files=later.groupby(["domain","file"]).ngroups)
    later.assign(donor_file=later.file.to_numpy()[donor]).to_csv(folder/"label_donors.csv",index=False)
    receipt["label_donors"]=digest(folder/"label_donors.csv")
    for arm in a.arms:
        train_arm(folder,arm,historic,examples,plan,labels,a.seed,scale,receipt)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output",type=Path,default=SCREEN)
    p.add_argument("--seed",type=int,default=42)
    p.add_argument("--steps",type=int,default=900)
    p.add_argument("--arms",nargs="+",choices=ARMS,default=ARMS)
    main(p.parse_args())
