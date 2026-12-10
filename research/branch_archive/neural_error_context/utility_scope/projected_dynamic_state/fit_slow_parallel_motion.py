"""Refit the parallel head with exactly matched observed-motion support."""

from pathlib import Path

import pandas as pd
import torch

from audit_coverage import write
from block_data import HERE, assemble
from context_data import MOTION, SIGNED
from fit_block_state import SEEDS
from fit_dynamic import setup
from fit_members import STAGES
from fit_phase import GZIP, output_rows, save, trusted
from fit_shear_transfer import OUT as SHEAR
from fit_slow_query_control import MODE
from fit_slow_state import OUT as LIVE, eval_arm, optimize
from kinematics_data import digest
from slow_state import SlowHead, slow_pack

OUT = HERE/"slow_parallel_motion"
CONTROL = "slow_motion_parallel"


def matched_motion(rows,fields,points,alpha):
    p = slow_pack(rows,fields,points,alpha)
    features = p.high.phase
    err,move = (features.support[k].sinh() for k in (SIGNED,MOTION))
    torch.testing.assert_close(err.square().sum(1),move.square().sum(1),atol=2e-6,rtol=5e-6)
    features.support[SIGNED] = features.support[MOTION]
    return p


def run():
    OUT.mkdir(exist_ok=True)
    (rows,bank,points),held,alpha,scales,identity = assemble()
    train = matched_motion(rows,bank,points,alpha)
    y = bank["y"].cuda()
    w = y.new_tensor(rows.domain.map(scales).to_numpy())
    prepared = [(r,b,matched_motion(r,b,p,alpha)) for r,b,p in held]
    for seed in SEEDS:
        folder = OUT/str(seed)
        folder.mkdir(exist_ok=True)
        base = SHEAR/str(seed)
        trusted(base,"draws.csv.gz")
        draw = pd.read_csv(base/"draws.csv.gz").source_index.to_numpy().reshape(-1,8)
        spec = folder/"definition.json"
        code = ("fit_slow_parallel_motion.py","fit_slow_state.py","slow_state.py","state_head.py")
        write(spec,dict(code={k:digest(HERE/k) for k in code},data=identity,seed=seed,
                        draws=digest(base/"draws.csv.gz"),support="strictly_energy_matched_observed_motion"))
        fit = folder/"trained"
        optimize(fit,train,y,w,draw,MODE,seed,digest(spec))
        raw = []
        for stage in STAGES:
            trusted(fit,f"step{stage}.pt")
            net = SlowHead(train.high.phase.shared.shape[1]).cuda().eval()
            net.load_state_dict(torch.load(fit/f"step{stage}.pt",weights_only=True,map_location="cpu"))
            for r,b,p in prepared:
                point,_,_ = eval_arm(net,p,MODE)
                output_rows(raw,r,CONTROL,stage,seed,point,b["y"],p.anchor.cpu())
        pd.DataFrame(raw).to_csv(folder/"physical_leads.csv.gz",index=False,compression=GZIP)
        save(folder,definition=digest(spec),fit=digest(fit/"receipt.json"),matched=digest(LIVE/str(seed)/MODE/"receipt.json"),
             updates=len(draw),new_native_denoises=0,new_confirmation_opened=0)
        print(seed,CONTROL,len(draw),flush=True)
    save(OUT,fit={seed:digest(OUT/str(seed)/"receipt.json") for seed in SEEDS},new_native_denoises=0,new_confirmation_opened=0,
         updates=len(SEEDS)*len(draw))


if __name__=="__main__":
    setup()
    run()
