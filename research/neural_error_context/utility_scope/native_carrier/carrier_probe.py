"""Test whether one issued native trajectory predicts useful spatial residual transport."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F

from analyze_alignment import paired
from episode_data import Support
from frozen_inputs import load_activity, load_registered
from history_basis import XOnlyCenter
from kinematics_data import device, digest, local_fit
from readout_data import VALID

HERE = Path(__file__).resolve().parent
CENTRES = ("simple_refit","prior_final","strong_state_history")
REFERENCES = ("previous","observed","history","reversed","opposite","mean_native")


def tile_means(v):
    n,_,t,h,w = v.shape
    return F.avg_pool2d(v.transpose(1,2).reshape(n*t,2,h,w),8).reshape(n,t,2,h//8,w//8)


def pixels(x,b,h):
    n,_,t,height,width = x.shape
    raw = x.unflatten(2,(4,5)).transpose(1,2).reshape(n*4,2,5,height,width)
    velocity,confidence,_ = local_fit(raw.contiguous())
    velocity = velocity.reshape(n,4,height//8,width//8,2).permute(0,1,4,2,3)
    confidence = confidence.reshape(n,4,1,height//8,width//8)
    parts = tile_means(raw.mean(2,keepdim=True)).reshape_as(velocity)
    changer = parts-parts.mean(1,keepdim=True)
    tracking = velocity-velocity.mean(1,keepdim=True)
    mass = confidence.clamp_min(0.001)
    num = (changer*tracking*mass).sum((1,3,4))
    den = (changer.square()*mass).sum((1,3,4))
    # Keep poorly identified observed sensitivity small using the observed physical speed scale.
    ridge = .02*(parts.square()*mass).sum((1,3,4)).clamp_min(1e-8)
    scale = (num/(den+ridge)).view(n,1,2,1,1)
    last = velocity[:,-1:].expand(-1,t,-1,-1,-1)
    boundary = tile_means(x[:,:,-1:])
    def offset(field):
        position = tile_means(field)
        preceding = torch.cat((boundary,position[:,:-1]),dim=1)
        innovation = .5*(position+preceding)-boundary
        return (scale*innovation).tanh()
    native = offset(b)
    history = offset(h)
    options = dict(observed=last, native=last+native, history=last+history,
                   reversed=last+native.flip(1), opposite=last-native,
                   mean_native=last+native.mean(1,keepdim=True))
    actual = {}
    for key,v in options.items():
        up = F.interpolate(v.flatten(0,1),(height,width),mode="bilinear",align_corners=False)
        actual[key] = up.unflatten(0,(n,t)).transpose(1,2).contiguous()
    nx,ny = native.flatten(1).square().mean(1),history.flatten(1).square().mean(1)
    return actual,torch.column_stack((nx.sqrt(),ny.sqrt(),last.flatten(1).square().mean(1).sqrt()))


def warp(field,displacement):
    n,c,t,h,w = field.shape
    assert c==2
    row,col = torch.meshgrid(torch.linspace(-1,1,h,device=field.device),
                             torch.linspace(-1,1,w,device=field.device),indexing="ij")
    grid = torch.stack((col,row),dim=-1)[None]
    factor = field.new_tensor([2/(w-1),2/(h-1)])
    delta = displacement.permute(0,2,3,4,1).reshape(n*t,h,w,2)*factor
    image = field.transpose(1,2).reshape(n*t,c,h,w)
    ans = F.grid_sample(image,grid-delta,mode="bilinear",padding_mode="border",align_corners=True)
    return ans.reshape(n,t,c,h,w).transpose(1,2)


def advect(source,displacement,lag):
    state = source
    for step in range(lag):
        state = warp(state,displacement[:,:,step+1:step+1+source.shape[2]])
    return state


def rms(field):
    return field.square().mean((1,3,4),keepdim=True).sqrt()


def score(y,prediction):
    margin = y-prediction
    return torch.stack((margin.square().mean((1,3,4)),prediction.square().mean((1,3,4)),
                        (y*prediction).mean((1,3,4))),dim=-1)


@torch.inference_mode()
def measure(pool,index,audit):
    rows = []
    for start in range(0,len(index),12):
        ix = np.arange(start,min(start+12,len(index)))
        x,b,h,y = [pool[k][ix] for k in ("x","native","strong_state_history","y")]
        flows,speed = pixels(x,b,h)
        if start==0:
            altered = y.flip(2)+10
            assert not torch.equal(altered,y)
            flows2,speed2 = pixels(x,b,h)
            assert all(torch.equal(flows[k],flows2[k]) for k in flows) and torch.equal(speed,speed2)
            before = x[:,:,:4]
            check = warp(before,torch.zeros_like(before))
            delta = float((before-check).abs().max())
            assert delta<3e-6,delta
            audit["zero_displacement_roundtrip"] = delta
        for centre in CENTRES:
            e = y-pool[centre][ix]
            for lag in (1,4):
                previous,target = e[:,:,:-lag],e[:,:,lag:]
                original_scale = rms(previous)
                arms = {"zero":torch.zeros_like(target),"previous":previous}
                arms.update((k,advect(previous,v,lag)) for k,v in flows.items())
                for option,field in arms.items():
                    for unit in ("as_issued","same_rms"):
                        value = field if unit=="as_issued" else field*original_scale/rms(field).clamp_min(1e-12)
                        result = score(target,value)
                        assert result.isfinite().all()
                        if option!="zero" and unit=="same_rms":
                            assert torch.allclose(rms(value),original_scale,atol=3e-6,rtol=1e-5)
                        tags = index.iloc[ix].to_dict("records")
                        for tag,arr,unit_speed in zip(tags,result.cpu().tolist(),speed.cpu().tolist()):
                            info = dict(tag,centre=centre,lag=lag,arm=option,normalization=unit,
                                        native_perturb_px=unit_speed[0],history_perturb_px=unit_speed[1],
                                        observed_px=unit_speed[2])
                            rows.extend(dict(info,lead=i+lag+1,mse=m,energy=a,dot=b)
                                        for i,(m,a,b) in enumerate(arr))
    return pd.DataFrame(rows)


def export(frame,destination):
    destination.mkdir(exist_ok=True,parents=True)
    frame.to_csv(destination/"physical_leads.csv.gz",index=False)
    keys = ["role","domain","stratum","centre","lag","normalization","rate","file","arm"]
    values = ["mse","energy","dot","native_perturb_px","history_perturb_px","observed_px"]
    files = frame.groupby(keys)[values].mean().reset_index()
    files.to_csv(destination/"files.csv",index=False)
    group_keys=keys[1:6]
    findings=[]
    for label,group in files.groupby(group_keys):
        for ref in REFERENCES:
            perf = paired(group[group.arm.isin(("native",ref))],"mse","arm","native",ref)
            if perf:
                findings.append(dict(zip(group_keys,label),reference=ref,**perf))
    output=pd.DataFrame(findings)
    output.to_csv(destination/"paired.csv",index=False)
    files.groupby([*group_keys,"arm"])[values].mean().to_csv(destination/"absolute.csv")


def main():
    device()
    helper = Support()
    history = XOnlyCenter()
    receipt = dict(source=digest(Path(__file__)),diagnostic_only_use_truth_previous=True,
                   native_calls=0,confirmed_records_opened=0,panels={})
    for panel in ("activity","canonical"):
        if panel=="activity":
            pool,index,identity = load_activity("development")
        else:
            pool,index,identity = load_registered(VALID,history,helper)
            index["stratum"] = "canonical"
        detail = dict(identity=identity,windows=len(index))
        frame = measure(pool,index,detail)
        export(frame,HERE/"scores"/panel)
        receipt["panels"][panel] = dict(detail,physical_records=len(frame))
        print(panel,len(index),"complete 20-frame forecasts:",len(frame),"conditional lead scores",flush=True)
    (HERE/"scores"/"receipt.json").write_text(json.dumps(receipt,indent=2)+"\n")


if __name__=="__main__":
    main()
