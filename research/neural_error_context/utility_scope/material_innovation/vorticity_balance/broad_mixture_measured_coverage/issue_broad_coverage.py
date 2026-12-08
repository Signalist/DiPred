"""Issue the registered coverage-trained model from a single native trajectory."""

import argparse
from pathlib import Path

import numpy as np
import torch

from acquire_poitiers import sha_file
from density_model import ARMS, predict, prepare
from fit_broad_coverage import OUT,ROOT,TREATMENTS
from fit_coverage_density import load
from fit_dictionary import STEPS,packet
from fit_pairs import AUX,auxiliary
from issue_conditioned import ContextIssuer
from issue_forecast_stress import audit
from run_innovations import read_json
from train_prefix import configure


class BroadIssuer(ContextIssuer):
    def __init__(self, fold, seed, dose, arm, step):
        super().__init__(fold,("expert_aligned",))
        directory = OUT/str(seed)
        path = directory/str(fold)/dose/arm
        assert sha_file(path/"receipt.json") == read_json(directory/"receipt.json")["fits"][f"{fold}/{dose}/{arm}"]
        self.head = load(path,step)
        self.aux = auxiliary(fold,read_json(AUX/"receipt.json"))
        self.arm = arm
        self.forecast_weights.update(broad_issuer=sha_file(__file__),
                                     broad_weights=sha_file(path/f"step{step}.pt"),
                                     broad_fit=sha_file(path/"receipt.json"))

    @torch.inference_mode()
    def field(self,panel,stage):
        inputs = self.prepare_fields(panel,stage)
        scale = tuple(inputs.past.new_tensor(self.standard[name]) for name in ("center","scale"))
        current,point = packet(inputs,scale,None,self.context_heads["expert_aligned"])
        return predict(self.head,prepare(current,point,panel.data["x"],self.aux),self.arm)[0].cpu()


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--fold",type=int,choices=(0,1,2),default=0)
    cli.add_argument("--seed",type=int,choices=(42,7,109),default=42)
    cli.add_argument("--dose",choices=TREATMENTS,default="wide_dose")
    cli.add_argument("--arm",choices=ARMS,default=ARMS[0])
    cli.add_argument("--step",type=int,choices=STEPS,default=480)
    cli.add_argument("--rate",type=int,choices=(1,2))
    cli.add_argument("--input",type=Path)
    cli.add_argument("--output",type=Path)
    cli.add_argument("--audit",action="store_true")
    args = cli.parse_args()
    if not args.audit and (args.input is None or args.output is None or args.rate is None or args.output.exists()):
        cli.error("Supply a physical observation window, its cadence and a new output path.")
    configure()
    torch.backends.cuda.matmul.allow_tf32 = False
    model = BroadIssuer(args.fold,args.seed,args.dose,args.arm,args.step)
    if args.audit:
        args.role = "measured"
        args.arm = f"{args.dose}_{args.arm}"
        audit(model,args,ROOT/"online")
        return
    past = np.load(args.input,allow_pickle=False)
    if past.shape != (2,20,32,64) or not np.isfinite(past).all():
        cli.error("Expected finite physical velocity shaped (2, 20, 32, 64).")
    x = torch.as_tensor(past,dtype=torch.float32,device="cuda").unsqueeze(0)
    result = model.correct(x,args.rate,*model.single_issue(x,args.rate))
    with args.output.open("xb") as handle:
        np.save(handle,result[0].numpy(),allow_pickle=False)


if __name__ == "__main__":
    main()
