"""Replace explicit Native queries while preserving the issued geometric coordinates."""

from dataclasses import replace
from pathlib import Path

import pandas as pd
import torch

from audit_coverage import write
from block_data import HERE, assemble
from fit_block_state import SEEDS
from fit_dynamic import setup
from fit_members import STAGES
from fit_phase import GZIP, output_rows, save, trusted
from fit_slow_state import OUT as LIVE, eval_arm, optimize
from fit_shear_transfer import OUT as SHEAR
from kinematics_data import digest
from slow_state import SlowHead, slow_pack
from state_head import pack

OUT = HERE/"slow_history_query"
CONTROL = "slow_history_query_parallel"
MODE = "slow_signed_parallel"


def history_query(rows,data,points,alpha):
    p = slow_pack(rows,data,points,alpha)
    regular = p.high
    h = pack(rows,data,points,alpha,history_query=True)
    assert torch.equal(h.anchor,regular.anchor)
    assert torch.equal(h.difference,regular.difference) and torch.equal(h.unit,regular.unit)
    for k in h.phase.support:
        assert torch.equal(h.phase.support[k],regular.phase.support[k])
    return replace(p,high=h)


def run():
    OUT.mkdir(exist_ok=True)
    (rows,bank,points),held,alpha,scales,identity = assemble()
    train = history_query(rows,bank,points,alpha)
    y = bank["y"].cuda()
    w = y.new_tensor(rows.domain.map(scales).to_numpy())
    prepared = [(r,b,history_query(r,b,p,alpha)) for r,b,p in held]
    for seed in SEEDS:
        folder = OUT/str(seed)
        folder.mkdir(exist_ok=True)
        saved = SHEAR/str(seed)
        trusted(saved,"draws.csv.gz")
        draws = pd.read_csv(saved/"draws.csv.gz").source_index.to_numpy().reshape(-1,8)
        spec = folder/"definition.json"
        code = ("fit_slow_query_control.py","fit_slow_state.py","slow_state.py","state_head.py")
        write(spec,dict(code={k:digest(HERE/k) for k in code},data=identity,seed=seed,
                        draws=digest(saved/"draws.csv.gz"),anchor_and_disagreement_still_native=True,explicit_query="history"))
        fit = folder/"trained"
        optimize(fit,train,y,w,draws,MODE,seed,digest(spec))
        output = []
        for stage in STAGES:
            trusted(fit,f"step{stage}.pt")
            net = SlowHead(train.high.phase.shared.shape[1]).cuda().eval()
            net.load_state_dict(torch.load(fit/f"step{stage}.pt",weights_only=True,map_location="cpu"))
            for r,b,p in prepared:
                point,_,_ = eval_arm(net,p,MODE)
                output_rows(output,r,CONTROL,stage,seed,point,b["y"],p.anchor.cpu())
        pd.DataFrame(output).to_csv(folder/"physical_leads.csv.gz",index=False,compression=GZIP)
        save(folder,definition=digest(spec),fit=digest(fit/"receipt.json"),matched=digest(LIVE/str(seed)/MODE/"receipt.json"),
             updates=len(draws),new_native_denoises=0,new_confirmation_opened=0)
        print(seed,CONTROL,len(draws),flush=True)
    save(OUT,fit={seed:digest(OUT/str(seed)/"receipt.json") for seed in SEEDS},new_native_denoises=0,new_confirmation_opened=0,
         frozen_base_retains_native=True,updates=len(SEEDS)*len(draws))


if __name__=="__main__":
    setup()
    run()
