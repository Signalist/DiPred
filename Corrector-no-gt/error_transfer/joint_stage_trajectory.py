"""Cache all four clean estimates from each unmodified single-trajectory DiPred call."""
import argparse
import json
from pathlib import Path

import torch
from torch.nn import functional as F

from flow import CHECKPOINT, Native, sha
from .data import CACHE, ROOT, Episodes, groups
from .full_residual import draw
from .full_residual_train import atomic_save
from .residual_change import dataset
from .simple_res_correspondence_score import load
from .simple_res_dynamics import SCALE

TAG = "joint_stage_trajectory"
LABELS = (99,66,33,0)
SIDE = 4


def paths(seed, role):
    name=f"{TAG}_{seed}_{role}"
    return CACHE/f"{name}.pt",ROOT/"results"/f"{name}_inputs.json"


@torch.inference_mode()
def collect(native, ds, role, seed):
    model, reach = load("long_pool_fixed",seed,native)
    rows=ds.cases(200,role,seed)
    path,meta=paths(seed,role)
    cases=[[row["file"],row["start"],row["re"]] for row in rows]
    cfg=dict(source=sha(Path(__file__)),backbone=sha(CHECKPOINT),role=role,seed=seed,cases=cases,
             reach=reach,labels=list(LABELS),physical_frames=20,side=SIDE,scale=SCALE)
    if path.exists() and meta.exists():
        saved=json.loads(meta.read_text())
        assert saved["config"]==cfg and saved["sha256"]==sha(path)
        return
    traces=[]
    bands=[]
    mse=[]
    difference=0.

    def capture(_, inputs, output):
        traces.append((int(inputs[1][0]),output))

    hook=native.net.net.register_forward_hook(capture)
    try:
        for batch in groups(rows,4):
            observed=ds.load(batch,200)
            history=observed[:,:,:20].contiguous()
            fields=[]
            errors=[]
            for t in range(0,200,20):
                traces.clear()
                raw=draw(native,history)
                assert tuple(v[0] for v in traces)==LABELS
                lifted=[F.avg_pool3d(y,(1,SIDE,SIDE)).half().cpu() for _,y in traces]
                fields.append(torch.stack(lifted,dim=1))
                clean=traces[-1][1]*native.std+native.mean
                difference=max(difference,float((raw-clean).abs().max()))
                torch.testing.assert_close(raw,clean,rtol=2e-6,atol=1e-7)
                correction=SCALE*model((history-native.mean)/native.std,(raw-native.mean)/native.std)
                history=(raw+correction).contiguous()
                err=(observed[:,:,20+t:40+t]-history)/SCALE
                errors.append(err.square().mean((1,2,3,4)).cpu())
            bands.append(torch.stack(fields,dim=1))
            mse.append(torch.stack(errors,dim=1))
    finally:
        hook.remove()
    stages=torch.cat(bands)
    errors=torch.cat(mse)
    prior=dataset(seed,role)
    assert cases==[list(row) for row in prior["config"]["episodes"]]
    torch.testing.assert_close(errors,prior["mse"].cpu(),rtol=2e-5,atol=2e-5)
    assert stages.shape==(len(rows),10,len(LABELS),2,20,8,16) and stages.isfinite().all()
    atomic_save(dict(config=cfg,stages=stages,baseline=errors),path)
    info=dict(config=cfg,sha256=sha(path),sample_calls=len(rows)*10*len(LABELS),
              final_velocity_max_difference=difference)
    meta.write_text(json.dumps(info,indent=2)+"\n")
    print(seed,role,stages.shape,info["sha256"],flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--seeds",nargs="+",type=int,default=(42,7))
    parser.add_argument("--roles",nargs="+",choices=("fit","dev"),default=("dev","fit"))
    args=parser.parse_args()
    native=Native()
    for role in args.roles:
        ds=Episodes("dipred",role)
        for seed in args.seeds:
            collect(native,ds,role,seed)
