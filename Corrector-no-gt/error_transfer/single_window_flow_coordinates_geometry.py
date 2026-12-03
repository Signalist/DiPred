"""Check the rotations and summarize the measured directions at the scored origins."""
import json
from pathlib import Path

import pandas as pd
import torch
from torch.nn import functional as F

from flow import PROTOCOL, fields, sha
from .data import groups
from .foil_archive import part
from .single_window_flow_coordinates import axis, rotate, transition
from .single_window_residual import BATCH, FRAMES
from .single_window_stage_amplitude import source_cases
from .single_window_transport_transfer import registered_cases
from .train_signed_field import R

TAG = "single_window_flow_coordinates_geometry"


def audit():
    rng=torch.Generator().manual_seed(19)
    axes=axis(torch.randn(2,128,2,generator=rng))
    x=torch.randn(2,FRAMES,128,8,generator=rng)
    rotated=rotate(x,axes)
    torch.testing.assert_close(rotate(rotated,axes,inverse=True),x,rtol=1.e-6,atol=1.e-6)
    torch.testing.assert_close(rotated.norm(dim=-1),x.norm(dim=-1),rtol=1.e-6,atol=1.e-6)
    pulse=torch.zeros_like(x)
    pulse[:,5,72,0]=1.
    matrix=.25*torch.eye(8)
    causal=transition(pulse,matrix,True)
    instant=transition(pulse,matrix,False)
    assert (causal[:,6,72,0]==.25).all()
    assert instant[:,6:].count_nonzero()==0


@torch.inference_mode()
def describe(cohort,cases,history,records):
    patch=F.avg_pool2d(history.mean(dim=2),kernel_size=4).flatten(2).transpose(1,2)
    central=axis(patch.mean(dim=1,keepdim=True))
    local=axis(patch)
    global_degrees=torch.rad2deg(torch.atan2(central[...,1],central[...,0])).abs().flatten()
    difference=torch.rad2deg((local*central).sum(dim=-1).clamp(-1.,1.).acos())
    reverse=(difference>90.).float().mean(dim=-1)
    median=difference.median(dim=-1).values
    for j,r in enumerate(cases):
        records.append(dict(dataset=cohort,condition=r["re"],file=r["file"],origin=r["start"],
                            abs_global_degrees=global_degrees[j].item(),median_local_offset_degrees=median[j].item(),
                            reverse_patch_fraction=reverse[j].item()))


def run():
    audit()
    rows=[]
    for cohort,cases in source_cases():
        for batch in groups(cases,BATCH):
            describe(cohort,batch,fields(batch,0,FRAMES),rows)
    for case in registered_cases():
        describe(case["dataset"],[case],part(case,case["start"],FRAMES),rows)
    path=R/f"{TAG}_windows.csv"
    table=pd.DataFrame(rows)
    table.to_csv(path,index=False)
    (R/f"{TAG}_verification.json").write_text(json.dumps(
        dict(code=sha(Path(__file__)),protocol=sha(PROTOCOL),frames_read=FRAMES,denoiser_calls=0,
             output=sha(path),audits=["inverse_rotation","norm_preservation","causal_response"]),indent=2)+"\n")
    print(table.drop(columns=["condition","file","origin"]).groupby("dataset").median().round(4).to_string())


if __name__=="__main__":
    run()
