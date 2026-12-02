"""Estimate matched physical-time kernels from measured source errors of the frozen strong Corrector."""
import time

import torch

from .data import Episodes, ROOT
from .joint_diffusion_probe import WINDOWS, moments
from .joint_window_response import relation
from .refinement_response import Path as Strong
from wake_audit.evaluate import configure


ASSET=ROOT/"weights/paired_source_error_geometry.pt"


@torch.inference_mode()
def build():
    data=Episodes("dipred","fit")
    by_file={}
    for row in data.cases(200,"fit",42):
        by_file.setdefault(row["file"],[]).append(row)
    model=Strong()
    kernels=[]
    started=time.perf_counter()
    for name,rows in by_file.items():
        s=data.load(rows,200)
        x=s[:,:,:20].contiguous()
        model.begin(x,200,[r["group"] for r in rows])
        previous=None
        for t in range(0,max(WINDOWS)+20,20):
            p=model.issue(t,"strong")[0]
            error=s[:,:,20+t:40+t]-p
            if t in WINDOWS:
                assert previous is not None
                c11,c21,_,_=relation(previous,error)
                within=moments(error)[0]
                kernels.append(torch.stack((within,c11,c21)))
            previous=error
    c=torch.stack(kernels).mean(0).cpu()
    torch.save(dict(within=c[0],shared=[c[1],c[2]],source_files=sorted(by_file),
                    windows=WINDOWS,source_pairs=len(kernels),seconds=time.perf_counter()-started,
                    centered_over="four measured release origins of the same source file and window"),ASSET)
    print("measured source kernel",len(kernels),flush=True)


if __name__=="__main__":
    configure("cuda")
    build()
