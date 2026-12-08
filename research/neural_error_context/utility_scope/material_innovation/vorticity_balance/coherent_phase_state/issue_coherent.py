"""Correct one legal 20-frame observation using a single native issuance."""

import argparse
from pathlib import Path

import numpy as np
import torch

from acquire_poitiers import sha_file
from density_model import predict, prepare
from fit_coherent import OUT, ROOT, load
from fit_dictionary import STEPS, packet
from fit_horizon_state import verify
from fit_pairs import AUX, auxiliary
from issue_conditioned import ContextIssuer
from issue_forecast_stress import audit
from phase_readout import ARMS, prepare as phase_inputs
from train_prefix import configure


class CoherentIssuer(ContextIssuer):
    def __init__(self, fold, seed, arm, step):
        super().__init__(fold,("expert_aligned",))
        parent = OUT/str(seed)
        path = parent/str(fold)/arm
        assert sha_file(path/"receipt.json") == verify(parent)["fits"][f"{fold}/{arm}"]
        self.phase = load(path,step)
        self.aux = auxiliary(fold,verify(AUX))
        self.arm = arm
        self.forecast_weights.update(coherent_issuer=sha_file(__file__),
                                     phase_weights=sha_file(path/f"step{step}.pt"),
                                     phase_fit=sha_file(path/"receipt.json"))

    @torch.inference_mode()
    def field(self,panel,stage):
        inputs = self.prepare_fields(panel,stage)
        scale = tuple(inputs.past.new_tensor(self.standard[k]) for k in ("center","scale"))
        current, point = packet(inputs,scale,None,self.context_heads["expert_aligned"])
        cues = phase_inputs(prepare(current,point,panel.data["x"],self.aux))
        return predict(self.phase,cues,self.arm)[0].cpu()


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--fold",type=int,choices=(0,1,2),default=0)
    cli.add_argument("--seed",type=int,choices=(42,7,109),default=42)
    cli.add_argument("--arm",choices=ARMS,default=ARMS[0])
    cli.add_argument("--step",type=int,choices=STEPS,default=480)
    cli.add_argument("--rate",type=int,choices=(1,2))
    cli.add_argument("--input",type=Path)
    cli.add_argument("--output",type=Path)
    cli.add_argument("--audit",action="store_true")
    args = cli.parse_args()
    if not args.audit and (args.input is None or args.output is None or args.rate is None or args.output.exists()):
        cli.error("Supply a physical 20-frame observation, cadence and a new output path.")
    configure()
    torch.backends.cuda.matmul.allow_tf32 = False
    model = CoherentIssuer(args.fold,args.seed,args.arm,args.step)
    if args.audit:
        args.role = "measured"
        audit(model,args,ROOT/"online")
        return
    window = np.load(args.input,allow_pickle=False)
    if window.shape != (2,20,32,64) or not np.isfinite(window).all():
        cli.error("Expected finite velocity in m/s with shape (2, 20, 32, 64).")
    x = torch.as_tensor(window,dtype=torch.float32,device="cuda").unsqueeze(0)
    result = model.correct(x,args.rate,*model.single_issue(x,args.rate))
    with args.output.open("xb") as handle:
        np.save(handle,result[0].numpy(),allow_pickle=False)


if __name__ == "__main__":
    main()
