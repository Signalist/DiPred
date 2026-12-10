"""Issue the learned oscillator readout on a single legal Native trajectory."""

import argparse
from pathlib import Path

import numpy as np
import torch

from acquire_poitiers import sha_file
from density_model import predict,prepare
from fit_dictionary import packet
from fit_dynamic_oscillator import OUT,ROOT,STEPS,directions,restore
from fit_horizon_state import verify
from fit_pairs import AUX,auxiliary
from issue_conditioned import ContextIssuer
from issue_forecast_stress import audit
from oscillator_opportunity import extrapolate
from probe_actuation import OUT as PROBE,describe,predict as estimate_frequency
from train_prefix import configure


class OscillatorIssuer(ContextIssuer):
    def __init__(self,fold,step,arm,seed):
        super().__init__(fold,("expert_aligned",))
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
        self.forecast_weights.update(oscillator_issuer=sha_file(__file__),clock_state=sha_file(archive),
                                     dynamic_fit=sha_file(path/"receipt.json"),dynamic_weights=sha_file(path/f"step{step}.pt"))

    @torch.inference_mode()
    def field(self,panel,stage):
        past=panel.data["x"]
        rate=panel.data["rows"].rate.to_numpy()
        _,features=describe(past,rate)
        frequency=estimate_frequency(self.estimator,features)
        oscillator=extrapolate(past,frequency,rate).to(past)
        context=self.prepare_fields(panel,stage)
        scale=tuple(context.past.new_tensor(self.standard[k]) for k in ("center","scale"))
        current,p=packet(context,scale,None,self.context_heads["expert_aligned"])
        ready=prepare(current,p,past,self.aux)
        return predict(self.head,directions(ready,{"oscillator":oscillator}),self.arm)[0].cpu()


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--fold",choices=(0,1,2),type=int,default=0)
    cli.add_argument("--seed",type=int,default=42)
    cli.add_argument("--step",type=int,choices=STEPS,default=480)
    cli.add_argument("--arm",choices=("oscillator","motion_error"),default="oscillator")
    cli.add_argument("--rate",type=int,choices=(1,2))
    cli.add_argument("--input",type=Path)
    cli.add_argument("--output",type=Path)
    cli.add_argument("--audit",action="store_true")
    args=cli.parse_args()
    if not args.audit and (args.input is None or args.output is None or args.rate is None or args.output.exists()):
        cli.error("Supply a physical velocity history, cadence and new output path.")
    configure()
    torch.backends.cuda.matmul.allow_tf32=False
    model=OscillatorIssuer(args.fold,args.step,args.arm,args.seed)
    if args.audit:
        args.role="measured"
        audit(model,args,ROOT/"online")
        return
    arr=np.load(args.input,allow_pickle=False)
    if arr.shape!=(2,20,32,64) or not np.isfinite(arr).all():
        cli.error("Expected finite velocity of shape (2,20,32,64).")
    x=torch.as_tensor(arr,dtype=torch.float32,device="cuda").unsqueeze(0)
    y=model.correct(x,args.rate,*model.single_issue(x,args.rate))
    with args.output.open("xb") as output:
        np.save(output,y[0].numpy(),allow_pickle=False)


if __name__=="__main__":
    main()
