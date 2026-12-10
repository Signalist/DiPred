"""Issue a coverage-trained correction from one unchanged native trajectory."""

import argparse
from pathlib import Path

import numpy as np
import torch

from acquire_poitiers import sha_file
from density_model import ARMS, DENSITIES, predict, prepare
from fit_coverage_density import OUT, ROOT, load
from fit_dictionary import STEPS, packet
from fit_pairs import AUX, auxiliary
from issue_conditioned import ContextIssuer
from issue_forecast_stress import audit
from run_innovations import read_json
from train_prefix import configure


class CoverageIssuer(ContextIssuer):
    def __init__(self, fold, seed, density, arm, step):
        super().__init__(fold, ("expert_aligned",))
        trained = OUT/str(seed)
        path = trained/str(fold)/density/arm
        assert sha_file(path/"receipt.json") == read_json(trained/"receipt.json")["fits"][f"{fold}/{density}/{arm}"]
        self.head = load(path,step)
        self.auxiliary = auxiliary(fold,read_json(AUX/"receipt.json"))
        self.arm = arm
        self.forecast_weights.update(
            coverage_issuer=sha_file(__file__), coverage_model=sha_file(ROOT/"density_model.py"),
            coverage_weights=sha_file(path/f"step{step}.pt"),
            forward_auxiliary=sha_file(AUX/str(fold)/"forward/prefix.pt"),
            backward_auxiliary=sha_file(AUX/str(fold)/"backward/prefix.pt"),
        )

    @torch.inference_mode()
    def field(self, panel, stage):
        inputs = self.prepare_fields(panel,stage)
        scale = tuple(inputs.past.new_tensor(self.standard[k]) for k in ("center","scale"))
        current, point = packet(inputs,scale,None,self.context_heads["expert_aligned"])
        return predict(self.head,prepare(current,point,panel.data["x"],self.auxiliary),self.arm)[0].cpu()


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--seed",type=int,choices=(42,7,109),default=42)
    cli.add_argument("--fold",type=int,choices=(0,1,2),default=0)
    cli.add_argument("--arm",choices=ARMS,default=ARMS[0])
    cli.add_argument("--density",choices=DENSITIES,default="dense")
    cli.add_argument("--step",type=int,choices=STEPS,default=480)
    cli.add_argument("--rate",type=int,choices=(1,2))
    cli.add_argument("--input",type=Path)
    cli.add_argument("--output",type=Path)
    cli.add_argument("--audit",action="store_true")
    args = cli.parse_args()
    if not args.audit and (args.input is None or args.rate is None or args.output is None or args.output.exists()):
        cli.error("Supply one observed window, its sampling cadence, and a new output path.")
    configure()
    torch.backends.cuda.matmul.allow_tf32 = False
    model = CoverageIssuer(args.fold,args.seed,args.density,args.arm,args.step)
    if args.audit:
        args.role = "measured"
        args.arm = f"{args.density}_{args.arm}"
        audit(model,args,ROOT/"online")
        return
    x = np.load(args.input,allow_pickle=False)
    if x.shape != (2,20,32,64) or not np.isfinite(x).all():
        cli.error("Expected finite physical velocity shaped (2, 20, 32, 64).")
    x = torch.as_tensor(x,dtype=torch.float32,device="cuda").unsqueeze(0)
    prediction = model.correct(x,args.rate,*model.single_issue(x,args.rate))
    with args.output.open("xb") as f:
        np.save(f,prediction[0].numpy(),allow_pickle=False)


if __name__ == "__main__":
    main()
