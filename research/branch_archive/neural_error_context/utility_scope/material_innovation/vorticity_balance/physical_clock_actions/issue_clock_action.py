"""Issue a time-aware corrector from exactly one Native DiPred prediction."""

import argparse
from pathlib import Path

import numpy as np
import torch

from acquire_poitiers import sha_file
from clock_model import predict as timed_prediction
from fit_clock import CONDITIONED,ROOT,SHELF,clock_pack,geometry,restore as restore_clock
from fit_experts import initial,predict as original_prediction
from fit_gain import OUTPUT,forecast as gain_prediction,restore as restore_gain,static
from gain_model import ARMS as GAINS,features,normalized
from issue_conditioned import ContextIssuer
from issue_forecast_stress import audit
from run_innovations import read_json
from train_prefix import configure

TIME = ("intrinsic_clock","labels_only_clock")
LEGAL = (*TIME,*GAINS)


class ClockActionIssuer(ContextIssuer):
    def __init__(self,fold,arms,interval=None):
        super().__init__(fold,("expert_aligned",))
        self.interval = interval
        self.actions = {}
        source = SHELF/"42"
        chip = source/f"clock_{fold}.json"
        assert sha_file(chip)==read_json(source/"receipt.json")["products"][chip.name]
        self.midpoint = read_json(chip)["reference_seconds"]
        gain = OUTPUT/"42"
        stat = gain/f"calibration_{fold}.json"
        assert sha_file(stat)==read_json(gain/"receipt.json")["products"][stat.name]
        self.gain_book = read_json(stat)
        self.forecast_weights.update(action_issuer=sha_file(__file__),source_clock=sha_file(chip),
                                     source_gain=sha_file(stat))
        for arm in arms:
            home = source if arm in TIME else gain
            path = home/str(fold)/arm
            assert sha_file(path/"receipt.json")==read_json(home/"receipt.json")["fits"][f"{fold}/{arm}"]
            model = restore_clock(path,480,initial(fold)) if arm in TIME else restore_gain(path,480)
            self.actions[arm] = model
            self.forecast_weights[arm] = sha_file(path/"step480.pt")

    def held_clock(self,fold):
        """Re-index the previous model without refitting or reading target data."""
        old = CONDITIONED/"expert_fits"/"42"
        folder = old/str(fold)/"expert_aligned"
        assert sha_file(folder/"receipt.json") == read_json(old/"receipt.json")["fits"][f"{fold}/expert_aligned"]
        return restore_clock(folder,480,initial(fold))

    @torch.inference_mode()
    def all_fields(self, data, diagnostic=False, old_time=None):
        norm = tuple(data.past.new_tensor(self.standard[key]) for key in ("center","scale"))
        context = geometry(data,norm,None)
        centers = data.centers[:,0]
        results = {}
        if diagnostic or any(arm in GAINS for arm in self.actions):
            prior,action,_ = original_prediction(self.context_heads["expert_aligned"],context,"expert_aligned")
            z = features(data,action,self.interval)
            center,scale = tuple(data.past.new_tensor(self.gain_book[k]) for k in ("center","scale_vector"))
            gain = normalized(centers,action,z,center,scale)
        if diagnostic or any(arm in TIME for arm in self.actions):
            packet = clock_pack(context,self.interval,self.midpoint)
        for arm,net in self.actions.items():
            if arm in TIME:
                results[arm] = timed_prediction(net,packet,arm)[0].cpu()
            else:
                results[arm] = gain_prediction(net,gain,arm)[0].cpu()
        if diagnostic:
            assert old_time is not None
            results.update(frozen=centers.cpu(),issued=prior.cpu())
            honest = timed_prediction(old_time,packet,"honest_seconds")[0]
            equivalent = timed_prediction(old_time,packet,"legacy_equivalent")[0]
            torch.testing.assert_close(equivalent,prior,atol=2e-6,rtol=2e-5)
            results["old_honest_seconds"] = honest.cpu()
            refs = static(centers,action,data.rates,self.gain_book)
            results.update({key:value.cpu() for key,value in refs.items()})
            # Two clock encodings are scored as separate fixed diagnostics at the facility.
            source_clock = clock_pack(context,None,self.midpoint)
            source_gain = normalized(centers,action,features(data,action),center,scale)
            results["intrinsic_equivalent"] = timed_prediction(
                self.actions["intrinsic_clock"],source_clock,"intrinsic_clock")[0].cpu()
            results["aligned_gain_equivalent"] = gain_prediction(
                self.actions["aligned_gain"],source_gain,"aligned_gain")[0].cpu()
        return results

    def field(self,panel,packet):
        point, = self.all_fields(self.prepare_fields(panel,packet)).values()
        return point


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--arm",choices=LEGAL,default="intrinsic_clock")
    cli.add_argument("--fold",type=int,choices=(0,1,2),default=0)
    cli.add_argument("--input",type=Path)
    cli.add_argument("--output",type=Path)
    cli.add_argument("--rate",type=int,choices=(1,2))
    cli.add_argument("--dt-s",type=float)
    cli.add_argument("--audit",action="store_true")
    args = cli.parse_args()
    if args.dt_s is not None and (not np.isfinite(args.dt_s) or args.dt_s<=0 or args.audit):
        cli.error("Use a positive known actual interval for normal issuance.")
    if not args.audit and (args.input is None or args.rate is None or args.output is None or args.output.exists()):
        cli.error("Supply an observation, its source rate and an unused output path.")
    configure()
    torch.backends.cuda.matmul.allow_tf32=False
    system = ClockActionIssuer(args.fold,(args.arm,),args.dt_s)
    if args.audit:
        args.seed,args.step,args.role = 42,480,"measured"
        audit(system,args,ROOT/"online")
    else:
        raw = np.load(args.input,allow_pickle=False)
        if raw.shape!=(2,20,32,64) or not np.isfinite(raw).all():
            cli.error("Expected a finite velocity array of shape (2,20,32,64).")
        x = torch.as_tensor(raw,device="cuda",dtype=torch.float32).unsqueeze(0)
        u = system.correct(x,args.rate,*system.single_issue(x,args.rate))
        with args.output.open("xb") as file:
            np.save(file,u[0].numpy(),allow_pickle=False)
