"""Audit the endpoint-anchored readout with a single legal Native issuance."""

import argparse

import numpy as np
import torch

from acquire_poitiers import sha_file
from fit_boundary_oscillator import OUT,ROOT,STEPS,restore
from fit_horizon_state import verify
from fit_pairs import AUX,auxiliary
from issue_conditioned import ContextIssuer
from issue_dynamic_oscillator import OscillatorIssuer
from issue_forecast_stress import audit
from probe_actuation import OUT as PROBE
from train_prefix import configure


class BoundaryIssuer(OscillatorIssuer):
    def __init__(self,fold,step,arm,seed):
        ContextIssuer.__init__(self,fold,("expert_aligned",))
        work=OUT/str(seed)
        path=work/str(fold)/arm
        assert sha_file(path/"receipt.json")==verify(work)["products_by_fit"][f"{fold}/{arm}"]
        state=verify(PROBE)
        archive=PROBE/"state.npz"
        assert sha_file(archive)==state["products"][archive.name]
        with np.load(archive,allow_pickle=False) as weights:
            self.estimator=tuple(weights[f"{fold}_ordered_{i}"] for i in range(4))
        self.head=restore(path,step)
        self.aux=auxiliary(fold,verify(AUX))
        self.arm=arm
        self.forecast_weights.update(boundary_issuer=sha_file(__file__),clock_state=sha_file(archive),
                                     boundary_fit=sha_file(path/"receipt.json"),boundary_weights=sha_file(path/f"step{step}.pt"))


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--fold",choices=(0,1,2),type=int,default=0)
    cli.add_argument("--seed",type=int,default=42)
    cli.add_argument("--step",type=int,choices=STEPS,default=480)
    cli.add_argument("--arm",choices=("anchored","anchored_motion"),default="anchored")
    args=cli.parse_args()
    configure()
    torch.backends.cuda.matmul.allow_tf32=False
    args.role="measured"
    model=BoundaryIssuer(args.fold,args.step,args.arm,args.seed)
    audit(model,args,ROOT/"online")


if __name__=="__main__":
    main()
