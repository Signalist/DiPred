"""Compare residual prediction and propagation in observed flow-aligned vector coordinates."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F

from flow import CHECKPOINT, PROTOCOL, Native, sha
from .data import groups
from .foil_archive import part
from .full_residual_train import atomic_save
from .signed_field_recurrence import UNIT
from .single_window_condition_transport import TAG as PRIOR, load_condition, roles
from .single_window_endpoint import BASE, center
from .single_window_frozen_observer import state_scores
from .single_window_lead_transfer import METRICS
from .single_window_patch_transport import MODES, PATCHES
from .single_window_residual import BATCH, FRAMES, checkpoint, measures, origins, stratum_weights, summarize
from .single_window_ridge_state import TAG as RIDGE, reconstruction
from .single_window_ridge_transfer import PREVIOUS, PROSPECTIVE, TAG as FIRST, digest
from .single_window_split_origins import LOCK as SHIFTED, TAG as ORIGINS
from .single_window_stage_amplitude import AmplitudeSpace
from .single_window_stage_linear import PENALTIES, TAG as LINEAR
from .single_window_stage_linear_transfer import TAG as REPLAY
from .single_window_stage_observer import WIDTH, project, trajectory_features
from .single_window_stage_shape import TAG as SHAPE
from .single_window_supervised_state_transfer import paired
from .single_window_transport_transfer import registered_cases
from .train_signed_field import R

TAG = "single_window_flow_coordinates"
MAIN = "local_flow"
ARMS = ("world", MAIN, "global_flow", "shifted_flow")
TRANSITIONS = ("flow_memory", "flow_current_map")
EXTRAS = ("rotate_inference", "memory_as_current")
REFS = ("shape_decoder", "linear_decoder", "simple", "capacity_simple")
PAIRS = tuple((MAIN,b) for b in ("world","global_flow","shifted_flow","rotate_inference",BASE,*REFS))
PAIRS += (("flow_memory",MAIN),("flow_memory","flow_current_map"),
          ("flow_memory","memory_as_current"),("flow_memory","capacity_simple"),
          ("global_flow","world"),("world","shape_decoder"),("flow_current_map",MAIN))
LOCK = R/f"{TAG}_registration.json"


def axis(velocity):
    speed=velocity.norm(dim=-1,keepdim=True)
    identity=torch.zeros_like(velocity)
    identity[...,0]=1.
    return torch.where(speed>1.e-6,velocity/speed.clamp_min(1.e-6),identity)


def frame(arm,data):
    observed=data["local_axis"]
    if arm=="world":
        zero=torch.zeros_like(observed)
        zero[...,0]=1.
        return zero
    if arm=="global_flow":
        return data["global_axis"].expand_as(observed)
    if arm in ("shifted_flow","rotate_inference"):
        shape=observed.shape
        return observed.reshape(-1,8,16,2).roll(4,dims=2).reshape(shape)
    return observed


def rotate(value,axes,inverse=False):
    u,v=value.split(MODES//2,dim=-1)
    a,b=axes[:,None].unbind(dim=-1)
    a,b=a[...,None],b[...,None]
    if inverse:
        return torch.cat((a*u-b*v,b*u+a*v),dim=-1)
    return torch.cat((a*u+b*v,a*v-b*u),dim=-1)


def rotated_input(x,axes):
    # The three spatial and lead coordinates sit between the two blocks.
    cut=4*MODES
    left=[rotate(g,axes) for g in x[...,:cut].split(MODES,dim=-1)]
    right=[rotate(g,axes) for g in x[...,cut+3:].split(MODES,dim=-1)]
    return torch.cat((*left,x[...,cut:cut+3],*right),dim=-1)


@torch.inference_mode()
def acquisition(native,prior,records):
    h,y=records[:,:,:FRAMES].contiguous(),records[:,:,FRAMES:]
    raw,c,views,calls=trajectory_features(native,prior,h)
    base=raw+c
    local=F.avg_pool2d(h.mean(dim=2),kernel_size=4).flatten(2).transpose(1,2)
    global_flow=local.mean(dim=1,keepdim=True)
    unit=native.std.flatten()
    assert unit.numel()==2
    velocity_scale=unit.repeat_interleave(MODES//2)
    common=views["common"]
    inputs=torch.cat((common[...,:3*MODES]*velocity_scale.repeat(3),common[...,3*MODES:],
                      views["decoder"]*velocity_scale.repeat(6)),dim=-1)
    return dict(inputs=center(inputs),local_axis=axis(local),global_axis=axis(global_flow),
                raw=center(project(raw/UNIT,prior.low)),fixed=center(project(base/UNIT,prior.low)),
                target=center(project((y-base)/UNIT,prior.low)),base=base,y=y),calls


@torch.inference_mode()
def collect(native,prior,dataset,rows):
    blocks,calls=[],0
    for cases in groups(rows,BATCH):
        data,n=acquisition(native,prior,dataset.load(cases,FRAMES))
        blocks.append({k:v.cpu() for k,v in data.items()})
        calls+=n
    assert calls==4*len(rows)
    return {k:torch.cat([d[k] for d in blocks]) for k in blocks[0]},calls


def proposal(data,arm,weight):
    axes=frame(arm,data)
    local=rotated_input(data["inputs"],axes)@weight
    return local,axes


def transition(state,weight,memory):
    if not memory:
        return torch.cat((state[:,:1],state[:,1:]+state[:,1:]@weight),dim=1)
    steps=[state[:,0]]
    for each in state.unbind(dim=1)[1:]:
        steps.append(each+steps[-1]@weight)
    return torch.stack(steps,dim=1)


def projection_stats(gram,removed,cross,x,source,target,span,samples):
    last=x.shape[-1]
    flat=x.flatten(1,2).double()
    w=flat*samples[:,None,None]
    gram += w.flatten(0,1).T @ flat.flatten(0,1)
    cross += w.flatten(0,1).T @ target.flatten(1,2).double().flatten(0,1)
    vectors=torch.stack(source,dim=2).double()
    interaction=torch.einsum("btpd,btspr->btsdr",x.double(),vectors)
    interaction=interaction.reshape(len(x),2*FRAMES,last*MODES)
    response=span.inverse @ interaction
    removed += ((interaction.transpose(1,2)@response)*samples[:,None,None]).sum(dim=0)


@torch.inference_mode()
def equations(fitting,direct=None):
    rows,packed=fitting
    width=WIDTH if direct is None else MODES
    keys=ARMS if direct is None else TRANSITIONS
    eye=torch.eye(MODES,device="cuda",dtype=torch.float64)
    unprojected={a:torch.zeros(width,width,device="cuda",dtype=torch.float64) for a in keys}
    removed={a:torch.zeros(width*MODES,width*MODES,device="cuda",dtype=torch.float64) for a in keys}
    cross={a:torch.zeros(width,MODES,device="cuda",dtype=torch.float64) for a in keys}
    weights=torch.as_tensor(stratum_weights(rows),device="cuda",dtype=torch.float64)
    for i in range(0,len(rows),BATCH):
        p=slice(i,i+BATCH)
        batch={k:v[p].cuda() for k,v in packed.items() if k not in ("y","base")}
        raw,fixed,target=(batch[k] for k in ("raw","fixed","target"))
        span=AmplitudeSpace(raw,fixed)
        y=span.split(target)[1]
        samples=weights[p]/(FRAMES*PATCHES)
        if direct is not None:
            j,axes=proposal(batch,MAIN,direct)
            base_direction=span.split(rotate(j,axes,inverse=True))[1]
            y=y-base_direction
        for arm in keys:
            if direct is None:
                axes=frame(arm,batch)
                x=rotated_input(batch["inputs"],axes)
            else:
                preceding=j[:,:-1] if arm=="flow_memory" else j[:,1:]
                x=center(torch.cat((torch.zeros_like(j[:,:1]),preceding),dim=1))
            fields=(rotate(raw,axes),rotate(fixed,axes))
            projection_stats(unprojected[arm],removed[arm],cross[arm], x,fields,rotate(y,axes),span,samples)
    result={}
    for a in keys:
        gram=torch.kron(unprojected[a],eye)-removed[a]
        gram=.5*(gram+gram.T)
        scale=gram.diag().clamp_min(1.e-10).sqrt()
        result[a]=(gram/(scale[:,None]*scale[None,:]),cross[a].flatten()/scale,scale)
    return result


@torch.inference_mode()
def solve(fitting,held,initial=None):
    normal=equations(fitting,initial)
    rows,packed=held
    w=stratum_weights(rows)
    chosen,selection={},[]
    for arm,(gram,cross,scale) in normal.items():
        width=WIDTH if initial is None else MODES
        eye=torch.eye(width*MODES,device="cuda",dtype=torch.float64)
        candidates=[(None,torch.zeros(width,MODES,device="cuda"))]
        for penalty in PENALTIES:
            weight=(torch.linalg.solve(gram+penalty*eye,cross)/scale).reshape(width,MODES).float()
            if initial is not None:
                weight=weight/(torch.linalg.matrix_norm(weight,ord=2)/.65).clamp_min(1.)
            candidates.append((penalty,weight))
        losses=[]
        for i in range(0,len(rows),BATCH):
            p=slice(i,i+BATCH)
            batch={k:v[p].cuda() for k,v in packed.items() if k not in ("y","base")}
            span=AmplitudeSpace(batch["raw"],batch["fixed"])
            if initial is None:
                axes=frame(arm,batch)
                x=rotated_input(batch["inputs"],axes)
                proposals=[x@weight for _,weight in candidates]
            else:
                j,axes=proposal(batch,MAIN,initial)
                proposals=[transition(j,weight,arm=="flow_memory") for _,weight in candidates]
            metrics=[]
            for y in proposals:
                update=span.split(center(rotate(y,axes,inverse=True)))[1]
                metrics.append((update-batch["target"]).square().mean((1,2,3)))
            losses.append(torch.stack(metrics,dim=1).cpu().numpy())
        scores=w @ np.concatenate(losses)
        best=int(scores.argmin())
        chosen[arm]=candidates[best][1]
        selection.extend(dict(arm=arm,penalty=penalty,held_low_mse=float(value),selected=i==best)
                         for i,((penalty,_),value) in enumerate(zip(candidates,scores)))
        print(arm,selection[-len(candidates)+best],flush=True)
    return chosen,selection


@torch.inference_mode()
def predict(prior,data,weights):
    span=AmplitudeSpace(data["raw"],data["fixed"])
    low={}
    for arm in (*ARMS,*EXTRAS,*TRANSITIONS):
        mapped=arm if arm in ARMS else MAIN
        if arm=="rotate_inference":
            axes=frame(arm,data)
            prediction=rotated_input(data["inputs"],axes)@weights[MAIN]
        else:
            prediction,axes=proposal(data,mapped,weights[mapped])
        if arm in (*TRANSITIONS,"memory_as_current"):
            read="flow_memory" if arm=="memory_as_current" else arm
            prediction=transition(prediction,weights[read],arm=="flow_memory")
        low[arm]=span.split(center(rotate(prediction,axes,inverse=True)))[1]
    return {BASE:data["base"],**{a:data["base"]+UNIT*reconstruction(z@prior.low.T) for a,z in low.items()}}


def append(rows,prior,data,weights,cohort,cases):
    for arm,field in predict(prior,data,weights).items():
        stats={**measures(field,data["y"]),**state_scores(field,data["y"],prior.low)}
        for j,r in enumerate(cases):
            rows.append(dict(dataset=cohort,file=r["file"],condition=r["re"],origin=r["start"],
                             seed=0,arm=arm,**{k:v[j].item() for k,v in stats.items()}))


def compare(rows,archive,replay,metadata):
    tag=f"{TAG}_transfer" if archive else TAG
    current=pd.DataFrame(rows)
    refs=pd.read_csv(replay).query("arm in @REFS or arm == @BASE")
    control=current.query("arm==@BASE").merge(refs.query("arm==@BASE"),
        on=["dataset","file","origin","arm"],suffixes=("_new","_old"),validate="one_to_one")
    assert len(control)==(current.arm==BASE).sum()
    for field in ("mse","lag4"):
        np.testing.assert_allclose(control[f"{field}_new"],control[f"{field}_old"],rtol=1.e-5,atol=1.e-11)
    table=pd.concat((current,refs.query("arm!=@BASE")),ignore_index=True)
    path=R/f"{tag}_windows.csv.gz"
    table.to_csv(path,index=False)
    cols=(*METRICS,"low_mse","low_lag1")
    report=paired(table,PAIRS,cols) if archive else summarize(table,PAIRS)
    report.to_csv(R/f"{tag}_paired.csv",index=False)
    (R/f"{tag}_verification.json").write_text(json.dumps(
        dict(backbone=sha(CHECKPOINT),protocol=sha(PROTOCOL),code=sha(Path(__file__)),frames=FRAMES,
             result=sha(path),prior=sha(replay),**metadata),indent=2)+"\n")
    print(report.query('metric=="mse"').round(5).to_string(index=False))


def reference(archive):
    shape=R/f"{SHAPE}{'_transfer' if archive else ''}_windows.csv.gz"
    linear=R/f"{REPLAY if archive else LINEAR}_windows.csv.gz"
    assert sha(shape)==json.loads(shape.with_name(shape.name.replace("_windows.csv.gz","_verification.json")).read_text())["output"]
    assert sha(linear)==json.loads(linear.with_name(linear.name.replace("_windows.csv.gz","_verification.json")).read_text())["output"]
    merged=R/f"{TAG}{'_transfer' if archive else ''}_reference.csv.gz"
    refs=pd.concat((pd.read_csv(shape).query('arm in ["shape_decoder","flow_current"]'),
                    pd.read_csv(linear).query('arm in ["linear_decoder","simple","capacity_simple"]')),ignore_index=True)
    refs.to_csv(merged,index=False)
    return merged


def fit():
    native,prior=Native(),load_condition(BASE)
    starts=json.loads((R/f"{RIDGE}_verification.json").read_text())["starts"]
    panels,calls={},{}
    for cohort,(dataset,n) in roles().items():
        rows=origins(dataset,n)
        assert [[r["file"],r["start"]] for r in rows]==starts[cohort]
        data,calls[cohort]=collect(native,prior,dataset,rows)
        panels[cohort]=rows,data
        print(cohort,len(rows),calls[cohort],flush=True)
    direct,selection=solve(panels["fit"],panels["source_selection"])
    maps,transition_selection=solve(panels["fit"],panels["source_selection"],direct[MAIN])
    del panels["fit"]
    models={**direct,**maps}
    for arm,w in models.items():
        atomic_save(dict(arm=arm,weight=w.cpu(),backbone=sha(CHECKPOINT)),checkpoint(arm,0,TAG))
    pd.DataFrame(selection+transition_selection).to_csv(R/f"{TAG}_selection.csv",index=False)
    output=[]
    for k,(cases,data) in panels.items():
        for i,batch in enumerate(groups(cases,BATCH)):
            p=slice(i*BATCH,i*BATCH+len(batch))
            append(output,prior,{name:values[p].cuda() for name,values in data.items()},models,k,batch)
    compare(output,False,reference(False),dict(exposure=calls,direct_parameters=WIDTH*MODES,
        transition_parameters=MODES**2,models={a:sha(checkpoint(a,0,TAG)) for a in models}))


def specification():
    src=R/f"{TAG}_verification.json"
    record=json.loads(src.read_text())
    for arm,digest_value in record["models"].items():
        assert sha(checkpoint(arm,0,TAG))==digest_value
    return dict(backbone=sha(CHECKPOINT),protocol=sha(PROTOCOL),code=sha(Path(__file__)),frames=FRAMES,
                fitting=sha(src),models=record["models"],prior=sha(checkpoint(BASE,0,PRIOR)),
                inputs={p.name:sha(p) for p in (PREVIOUS,PROSPECTIVE,SHIFTED)})


def transfer():
    assert json.loads(LOCK.read_text())==specification()
    native,prior=Native(),load_condition(BASE)
    weights={a:torch.load(checkpoint(a,0,TAG),map_location="cuda")["weight"] for a in (*ARMS,*TRANSITIONS)}
    first=json.loads((R/f"{FIRST}_verification.json").read_text())["input_digests"]
    interior=json.loads((R/f"{ORIGINS}_verification.json").read_text())["inputs"]
    known={(file,0):value for file,value in first.items()}
    known.update({(r["file"],r["origin"]):{k:r[k] for k in ("prefix","future")} for r in interior})
    rows,calls=[],0
    for case in registered_cases():
        raw=part(case,case["start"],2*FRAMES)
        assert dict(prefix=digest(raw[:,:,:FRAMES]),future=digest(raw[:,:,FRAMES:]))==known[(case["file"],case["start"])]
        data,used=acquisition(native,prior,raw)
        calls+=used
        append(rows,prior,data,weights,case["dataset"],[case])
    compare(rows,True,reference(True),dict(registration=sha(LOCK),denoiser_calls=calls))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task",choices=("fit","freeze","score"))
    args=parser.parse_args()
    if args.task=="fit":
        fit()
    elif args.task=="freeze":
        with LOCK.open("x") as handle:
            json.dump(specification(),handle,indent=2)
            handle.write("\n")
        print("registration",sha(LOCK),flush=True)
    else:
        transfer()
