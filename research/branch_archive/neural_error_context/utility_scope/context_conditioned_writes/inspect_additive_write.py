"""Apply same-weight write-path interventions on old PIV cases."""

from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from fit_conditional_writes import HERE,OUT as FIT
from fit_dynamic import setup
from fit_mixed_piv import base_meta,subset
from fit_phase import GZIP,output_rows,save,trusted
from fit_split_state import BASE
from kinematics_data import digest
from piv_bridge import SPLITS,loaded_bridge
from score_blend import KEYS,file_view
from score_mixed_piv import PIV,group_intervals,scope_folds
from score_split_state import book,comparisons
from conditional_head import ConditionalHead

OUT=HERE/"write_dependency"
STEP=1440
ARM="local_additive"


@torch.inference_mode()
def predictions(p,weights):
    trusted(weights.parent,weights.name)
    net=ConditionalHead().cuda().eval()
    net.load_state_dict(torch.load(weights,map_location="cpu",weights_only=True))
    ids=torch.arange(len(p.centre),device=p.centre.device)
    methods=("aligned","reflected_write","unsigned_write","reverse_support_write","removed_write")
    points={method:[] for method in methods}
    for j in ids.split(16):
        input_=p.initial[j]
        actual=net.observed(input_)
        physical,signed=input_[:,:40],input_[:,40:]
        unsigned=net.observed(torch.cat((physical,signed.abs()),dim=1))
        swapped=signed.reshape(len(j),2,4,*signed.shape[-2:]).flip(2).reshape_as(signed)
        reversed_support=net.observed(torch.cat((physical,swapped),dim=1))
        contributions=dict(zip(methods,(actual,actual.flip((-2,-1)),unsigned,reversed_support,torch.zeros_like(actual))))
        for method,v in contributions.items():
            if method=="aligned":
                y=net(p,j,ARM)[0]
            else:
                delta=v-actual
                width=delta.shape[1]
                def change(_layer,args):
                    q=args[0]
                    return (torch.cat((q[:,:width],q[:,width:2*width]+delta,q[:,2*width:]),dim=1),)
                hook=net.transition.register_forward_pre_hook(change)
                try:
                    y=net(p,j,ARM)[0]
                finally:
                    hook.remove()
            points[method].append(y.cpu())
    return {k:torch.cat(v) for k,v in points.items()}


def run(panel):
    values,parents=[],{}
    for j in scope_folds(panel):
        r,full,y,_,stamp=loaded_bridge(j)
        idx=np.flatnonzero(r.panel.eq(panel)&r.group.isin(SPLITS[j]))
        p,truth=subset(full,idx),y[idx].cpu()
        rows=base_meta(r.iloc[idx])
        previous=FIT/"42"/str(j)
        weight=previous/ARM/f"step{STEP}.pt"
        before=pd.read_csv(previous/panel/"physical_leads.csv.gz")
        guesses=predictions(p,weight)
        for intervention,point in guesses.items():
            output_rows(values,rows,intervention,STEP,42,point,truth,p.centre.cpu())
        output_rows(values,rows,BASE,STEP,42,p.centre.cpu(),truth,p.centre.cpu())
        keys=["input_sha256","lead"]
        frame=pd.DataFrame(values)
        result=frame[frame.arm.eq("aligned") & frame.input_sha256.isin(rows.input_sha256)]
        original=before[before.arm.eq(ARM)&before.checkpoint.eq(STEP)]
        pairs=result.merge(original,on=keys,validate="one_to_one",suffixes=("","_old"))
        assert len(pairs)==len(result)==len(original)
        np.testing.assert_allclose(pairs.mse,pairs.mse_old,atol=2e-9,rtol=2e-6)
        parents[str(j)]=dict(previous_weight=digest(weight),source=stamp)
    data=pd.DataFrame(values)
    f=book(data,(42,))
    baseline=pd.DataFrame(columns=KEYS)
    scores=comparisons(f,baseline,checks={"aligned":("reflected_write","unsigned_write","reverse_support_write","removed_write")})
    scores=group_intervals(scores,f,baseline,data)
    path=OUT/panel
    path.mkdir(exist_ok=True,parents=True)
    data.to_csv(path/"physical_leads.csv.gz",index=False,compression=GZIP)
    scores.to_csv(path/"paired.csv",index=False)
    save(path,seed=42,scope=panel,parents=parents,code=digest(Path(__file__)),refit=False,
         initializer_frozen_during_intervention=True,new_native_denoises=0,new_confirmation_opened=0)
    print(panel,flush=True)
    print(scores.query('seed=="mean_seed" and rate=="pooled" and metric=="mse"')[
        ["reference","effect_pct","reynolds_lo","reynolds_hi"]].to_string(index=False),flush=True)


if __name__=="__main__":
    setup()
    for name in PIV:
        run(name)
