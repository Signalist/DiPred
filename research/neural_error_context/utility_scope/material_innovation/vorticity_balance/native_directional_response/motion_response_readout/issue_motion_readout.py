"""Issue a learned motion readout with four native stages and one forward-mode tangent."""

import argparse
from pathlib import Path

import numpy as np
import torch
from torch.autograd import forward_ad

from acquire_poitiers import sha_file
from audit_direction import time_derivative
from density_model import predict,prepare
from fit_dictionary import packet
from fit_horizon_state import verify
from fit_motion_readout import ARMS,OUT,ROOT,STEPS,prepare_motion,restore
from fit_pairs import AUX,auxiliary
from hidden_cache import tensor_keys
from issue_conditioned import ContextIssuer
from issue_forecast_stress import audit
from issue_motion_source import history_tangents,load,raw_reference
from train_prefix import configure


class MotionIssuer(ContextIssuer):
    def __init__(self,fold,step,arm,verify_cache=False):
        super().__init__(fold,("expert_aligned",))
        path = OUT/"42"/str(fold)/arm
        assert sha_file(path/"receipt.json")==verify(OUT/"42")["products_by_fit"][f"{fold}/{arm}"]
        self.head = restore(path,step)
        self.aux = auxiliary(fold,verify(AUX))
        self.arm = arm
        self.frozen = load(fold,"cuda") if verify_cache else None
        self.forecast_weights.update(motion_issuer=sha_file(__file__),motion_fit=sha_file(path/"receipt.json"),
                                     motion_weights=sha_file(path/f"step{step}.pt"))

    def single_issue(self,x,rate):
        parent = self.engine.spatial.engine.reference.native.native
        network = parent.net
        params = history_tangents(x,x.new_full((len(x),),rate),self.aux["forward"])["motion_history"]
        normal = params/parent.std
        original = network.rollout
        saved = {"raw":raw_reference(params)}
        calls = []

        def observer(_,args,result):
            if int(args[1][0])==33:
                primal,_ = forward_ad.unpack_dual(result)
                saved["probe"] = time_derivative(primal)*parent.std

        def same_rollout(history,*args,**kwargs):
            calls.append(len(history))
            # The surrounding frozen comparators enter inference mode. Preserve the
            # same primal rollout while allowing the selected forward derivative.
            with torch.inference_mode(False),torch.no_grad(),forward_ad.dual_level():
                active = forward_ad.make_dual(history.clone(),normal)
                value = original(active,*args,**kwargs)
                point,tangent = forward_ad.unpack_dual(value)
                assert tangent is not None and tangent.isfinite().all()
                saved["jvp"] = tangent*parent.std
            return point

        assert "rollout" not in network.__dict__
        network.rollout = same_rollout
        handle = network.net.register_forward_hook(observer)
        try:
            result,hidden = super().single_issue(x,rate)
        finally:
            del network.rollout
            handle.remove()
        assert calls==[len(x)] and set(saved)=={"raw","probe","jvp"}
        return result,(hidden,saved)

    @torch.inference_mode()
    def field(self,panel,packet_and_directions):
        if isinstance(packet_and_directions[1],dict):
            packet_,directions = packet_and_directions
        else:
            assert self.frozen is not None
            hashes = self.frozen["held_hash"]
            indices = [hashes.index(k) for k in tensor_keys(panel.data["x"])]
            directions = {k:v[indices] for k,v in self.frozen["held"].items()}
            packet_ = packet_and_directions
        features = self.prepare_fields(panel,packet_)
        scale = tuple(features.past.new_tensor(self.standard[k]) for k in ("center","scale"))
        fields,point = packet(features,scale,None,self.context_heads["expert_aligned"])
        x = prepare_motion(prepare(fields,point,panel.data["x"],self.aux),directions)
        return predict(self.head,x,self.arm)[0].cpu()


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--fold",default=0,type=int,choices=(0,1,2))
    cli.add_argument("--step",default=480,type=int,choices=STEPS)
    cli.add_argument("--arm",default="propagated",choices=ARMS)
    cli.add_argument("--input",type=Path)
    cli.add_argument("--output",type=Path)
    cli.add_argument("--rate",type=int,choices=(1,2))
    cli.add_argument("--audit",action="store_true")
    args = cli.parse_args()
    if not args.audit and (args.input is None or args.rate is None or args.output is None or args.output.exists()):
        cli.error("Supply a physical velocity history, cadence and new output path.")
    configure()
    torch.backends.cuda.matmul.allow_tf32=False
    model = MotionIssuer(args.fold,args.step,args.arm,args.audit)
    if args.audit:
        args.role,args.seed = "measured",42
        audit(model,args,ROOT/"online")
        return
    obs = np.load(args.input,allow_pickle=False)
    if obs.shape!=(2,20,32,64) or not np.isfinite(obs).all():
        cli.error("Expected finite physical velocity in (2,20,32,64) shape.")
    x = torch.as_tensor(obs,dtype=torch.float32,device="cuda").unsqueeze(0)
    y = model.correct(x,args.rate,*model.single_issue(x,args.rate))
    with args.output.open("xb") as out:
        np.save(out,y[0].numpy(),allow_pickle=False)


if __name__=="__main__":
    main()
