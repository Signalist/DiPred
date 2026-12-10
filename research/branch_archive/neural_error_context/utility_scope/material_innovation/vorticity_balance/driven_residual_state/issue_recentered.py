"""Issue the recentered-state experiment with one frozen DiPred forecast."""

import argparse
from pathlib import Path

from fit_recentered import RUN, restore

import numpy as np
import torch

from acquire_poitiers import sha_file
from fit_horizon_state import verify
from issue_driven import DrivenIssuer
from issue_prospective_band import TIMES
from train_prefix import configure


class RecenteredIssuer(DrivenIssuer):
    def __init__(self, fold, medium, arm, step):
        super().__init__(fold,medium,arm,42,240,step)
        path = RUN/str(fold)/arm
        assert verify(RUN)["fits"][f"{fold}/{arm}"] == sha_file(path/"receipt.json")
        self.state = restore(path,step)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--medium",choices=("piv","cfd"),required=True)
    p.add_argument("--rate",type=int,choices=(1,2),required=True)
    p.add_argument("--fold",type=int,choices=(0,1,2),default=0)
    p.add_argument("--arm",choices=("driven_recurrent","matched_parallel"),default="driven_recurrent")
    p.add_argument("--step",type=int,choices=(120,240),default=240)
    a = p.parse_args()
    v = np.load(a.input,allow_pickle=False)
    if v.shape != (2,20,32,64) or not np.isfinite(v).all() or a.output.exists():
        p.error("Supply finite physical velocities with shape (2, 20, 32, 64) and an unused output.")
    configure()
    torch.backends.cuda.matmul.allow_tf32 = False
    x = torch.as_tensor(v,dtype=torch.float32,device="cuda").unsqueeze(0)
    model = RecenteredIssuer(a.fold,a.medium,a.arm,a.step)
    forecast = model.correct(x,a.rate,*model.single_issue(x,a.rate))
    engine = model.engine.spatial.engine
    assert engine.steps == TIMES and engine.reference.denoises == 4
    assert forecast.shape == x.shape and forecast.isfinite().all()
    with a.output.open("xb") as f:
        np.save(f,forecast[0].numpy(),allow_pickle=False)
    print("Issued 20 physical velocity frames using four Native denoises.")


if __name__=="__main__":
    main()
