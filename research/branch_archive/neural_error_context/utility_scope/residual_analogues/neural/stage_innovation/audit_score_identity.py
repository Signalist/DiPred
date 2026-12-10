"""Check the noise-coordinate identity on the actual frozen four-step sampler."""

import json

import pandas as pd
import torch

from error_transfer.local_pulse_credit import Trajectory
from error_transfer.reflected_residual_training import Reference
from fit_material import set_device
from flow import Native
from kinematics_data import digest
from revision_data import load_roles
from stage_directions import HERE

OUT=HERE/"score_identity"
TIMES=(99,66,33,0)


@torch.inference_mode()
def main():
    set_device()
    OUT.mkdir(exist_ok=True)
    sample,idx,idn=load_roles(("source_selection",),["x","native"])
    indices=idx.loc[idx["shift"].eq(0)].index[:3].to_numpy()
    model=Native()
    net=model.net.net
    records=[]
    for ix in indices:
        x=sample["x"][ix:ix+1].contiguous()
        input_path,clean_path,labels=[],[],[]
        def capture(_,args):
            input_path.append(args[0].clone())
            labels.append(int(args[1][0]))
        a=net.register_forward_pre_hook(capture)
        b=net.out.register_forward_hook(lambda _,args,out:clean_path.append(out.unflatten(1,(2,20)).clone()))
        try:
            with Trajectory(model) as trace:
                final,_=trace.issue(Reference(None),None,x,0)
                assert trace.calls==4
        finally:
            a.remove()
            b.remove()
        assert tuple(labels)==TIMES and len(input_path)==len(clean_path)==4
        assert torch.count_nonzero(input_path[0])==0 and model.net.abar[3]==0
        alpha=[model.net.abar[t//33] for t in TIMES]
        epsilon=[(z-s.sqrt()*u)/(1-s).sqrt() for z,u,s in zip(input_path,clean_path,alpha)]
        assert torch.count_nonzero(epsilon[0])==0
        first=(input_path[1]/alpha[1].sqrt()-clean_path[0]).abs().max().item()
        gap=(final-sample["native"][ix:ix+1]).abs().max().item()
        assert first<3e-6 and gap<2e-4
        for j,(a,b) in enumerate(zip(TIMES,TIMES[1:])):
            s=alpha[j+1]
            r=(s/(1-s)).sqrt()
            expected=r*(clean_path[j]-clean_path[j+1])
            measured=epsilon[j+1]-epsilon[j]
            err=(expected-measured).abs().max().item()
            assert err<1e-5
            records.append(dict(file=idx.loc[ix,"file"],origin=int(idx.loc[ix,"origin"]),from_stage=a,to_stage=b,
                                alpha=float(s),max_noise_relation_error=err,first_clean_reconstruction_max=first,
                                cached_final_max_m_s=gap,one_native_trajectory=True,updates=4))
    table=pd.DataFrame(records)
    table.to_csv(OUT/"physical_audit.csv",index=False)
    stamp=dict(code=digest(HERE/"audit_score_identity.py"),archive=idn,stages=list(TIMES),live_windows=len(indices),
               max_noise_identity_error=float(table.max_noise_relation_error.max()),
               initial_state="exact zero under sign=0",independent_confirmation_opened=0)
    (OUT/"receipt.json").write_text(json.dumps(stamp,indent=2)+"\n")
    print("Verified signed noise differences on",len(table),"real trajectory transitions",flush=True)


if __name__=="__main__":
    main()
