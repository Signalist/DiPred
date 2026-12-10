"""Replicate the real 20-frame screen at a doubled budget without data selection."""

import argparse
import json
from pathlib import Path
import time

import torch

from fit_material import banks, fixed_scales, report, score, set_device, train
from fit_modal import schedule
from kinematics_data import digest
from material import ARMS, HERE
from state_data import CHECKPOINT


def main(args):
    set_device()
    pools,index,source=banks()
    criteria=fixed_scales(pools[0],index[0])
    divisors=[torch.tensor([criteria[k] for k in labels.domain],device="cuda") for labels in index[:2]]
    checks=(360,720)
    prior=HERE/"screen"/"42"/"receipt.json"
    origin=json.loads(prior.read_text())
    assert source==origin["upstream"] and origin["native_checkpoint"]==digest(CHECKPOINT)
    for seed in args.seed:
        dest=args.out/str(seed)
        dest.mkdir(exist_ok=True,parents=True)
        begin=time.monotonic()
        draws=schedule(index[0],index[1],checks[-1],seed)
        training={}
        for arm in ARMS:
            training[arm]=train(dest,arm,pools[:2],index[:2],divisors,draws,seed,checks)
        identity=dict(code=digest(Path(__file__)),training_code=digest(HERE/"fit_material.py"),
                      model=digest(HERE/"material.py"),native_checkpoint=digest(CHECKPOINT),
                      upstream=source,training=training,seed=seed,checkpoints=list(checks),
                      previous_screen=digest(prior),fixed_training_mse_scale=criteria,
                      fit_native_calls=0,confirmation_files_opened=0,original_file_splits_same=True)
        (dest/"fit.json").write_text(json.dumps(identity,indent=2)+"\n")
        table=score(dest,pools[2:],index[2:],training,checks)
        report(table,dest)
        identity.update(done=True,physical_records=len(table),seconds=time.monotonic()-begin)
        (dest/"receipt.json").write_text(json.dumps(identity,indent=2)+"\n")
        print("Finished source-only replication seed",seed,flush=True)


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,default=HERE/"replication")
    p.add_argument("--seed",type=int,nargs="+",default=(42,7,109))
    main(p.parse_args())
