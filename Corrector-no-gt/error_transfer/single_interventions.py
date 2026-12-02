"""Audit time ordering and equal-energy signed interventions on common development histories."""
import json
import torch

from flow import fields, records
from .calibrated_modes import SignedGain, file
from .data import ROOT
from .modal_covariance import ConditionalModes


@torch.inference_mode()
def run():
    x=fields([dict(r,start=0) for r in records("development")[::4]],0,20)
    model=SignedGain()
    model.begin(x,200,"ordered")
    w=torch.load(file("ordered","speed_lead",42),map_location="cuda")["w"]
    strong=model.path.strong
    match=strong.base.system.bg.templates.context(x)
    permuted=x.reshape(len(x),2,4,5,32,64)[:,:,[2,0,3,1]].reshape_as(x)
    changes={}
    for mode in ("ordered","unordered"):
        bank=ConditionalModes()
        bank.begin(x,strong.background,match,200,mode)
        a=bank.pred.clone()
        bank.begin(permuted,strong.background,match,200,mode)
        changes[mode]=float((a-bank.pred).square().mean().sqrt()/a.square().mean().sqrt().clamp_min(1e-12))
    assert changes["unordered"]<1e-4 and changes["ordered"]>1e-3
    dc=energy=orth=0.
    wave=0.
    for t in range(0,200,20):
        p,f=model.predict(t,None,"full")
        main=model.release(t,p,f,"speed_lead",w,"full")
        if t:
            minus=model.release(t,p,f,"speed_lead",w,"opposite")
            amp=model.release(t,p,f,"speed_lead",w,"energy")
            for control in (minus,amp):
                dc=max(dc,float((main.mean(2)-control.mean(2)).abs().max()))
                def ac(v):return v-v.mean(2,keepdim=True)
                a,b=ac(main),ac(control)
                v1,v2=(v.square().mean((2,3,4)) for v in (a,b))
                energy=max(energy,float(((v1-v2).abs()/v1.clamp_min(1e-12)).max()))
            wave=max(wave,float((main-minus).square().mean().sqrt()))
            dir=f[1];carrier=p-p.mean(2,keepdim=True)
            cos=(dir*carrier).sum((2,3,4)).abs() / (dir.square().sum((2,3,4))*carrier.square().sum((2,3,4))).clamp_min(1e-18).sqrt()
            orth=max(orth,float(cos.max()))
        strong.h=main.contiguous()
    assert dc<1e-5 and energy<1e-4 and orth<1e-4 and wave>1e-7
    obj=dict(development_files=[r["file"] for r in records("development")[::4]],new_branch_first_active_lead=21,
             temporal_group_permutation_relative_change=changes,common_history_max_physical_mean_diff=dc,
             common_history_max_relative_ac_energy_diff=energy,max_abs_wave_cosine_with_existing_fluctuation=orth,
             largest_plus_minus_rms=wave)
    path=ROOT/"results/single_diffusion_interventions.json"
    path.write_text(json.dumps(obj,indent=2)+"\n")
    print(path.read_text(),flush=True)


if __name__=="__main__":
    run()
