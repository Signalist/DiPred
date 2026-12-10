"""Score fixed source training windows at both written checkpoints without further fitting."""

import numpy as np
import pandas as pd
import torch

from calibration_data import source
from differential_data import Support
from fit_dynamic import setup
from fit_phase import save, trusted
from stage_refinement_fields import filestamp

from rank_model import ARMS, EnvelopeReader
from rank_packets import training
from run_rank_state import OUT, STEPS, update


@torch.no_grad()
def run():
    setup()
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32=False
    source_bank,_,_=source()
    helper=Support()
    notes=[]
    for fit in sorted((OUT/"fits").glob("*/*/leads.csv.gz")):
        root=fit.parent
        rec=trusted(root,fit.name)
        fold,seed=rec["fold"],rec["seed"]
        m,y,p=training(seed,fold,source_bank,helper)
        assert len(m)==rec["source_windows"] and sorted(m.file.unique())==rec["source_files"]
        nom=p["risk0"]
        net=EnvelopeReader().cuda()
        target=m[["file","group","origin","rate"]]
        arms=("frozen",*ARMS)
        regions={"full":slice(None),"first":slice(0,1),"first5":slice(0,5),"last5":slice(-5,None)}
        for step in STEPS:
            for arm in arms:
                if arm=="frozen":
                    mse=nom
                else:
                    filename=f"step{step}.pt"
                    trusted(root/arm,filename)
                    net.load_state_dict(torch.load(root/arm/filename,map_location="cpu",weights_only=True))
                    _,_,mse=update(net,arm,p,slice(None),nom)
                for name,where in regions.items():
                    r=target.assign(mse=mse[:,where].mean(1).cpu().numpy(),base=nom[:,where].mean(1).cpu().numpy())
                    notes.append(r.assign(arm=arm,step=step,scope=rec["scope"],seed=seed,fold=fold,region=name))
        print("source fit fixed sample",seed,fold,flush=True)
    q=pd.concat(notes,ignore_index=True)
    dest=OUT/"source_fit_audit"
    dest.mkdir(exist_ok=True)
    q.to_csv(dest/"windows.csv",index=False)
    group=["scope","arm","step","region"]
    f=q.groupby([*group,"file"])[["mse","base"]].mean().groupby(level=group).mean().reset_index()
    f.assign(gain_pct=100*(1-f.mse/f.base)).to_csv(dest/"point.csv",index=False)
    save(dest,source_code=filestamp(__file__),checkpoint_refitting=False,new_native_denoises=0,new_confirmation_opened=0)


if __name__=="__main__":
    run()
