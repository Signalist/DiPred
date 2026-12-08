"""Issue a legal observation-conditioned corrector from one original DiPred call."""

import argparse
from pathlib import Path

import numpy as np
import torch

from acquire_poitiers import sha_file
from conditioned_model import describe, predict as single_predict, prepare
from experts_model import ARMS as EXPERTS, predict as expert_predict
from fine_query import design
from fit_conditioned import ROOT, restore as single_restore
from fit_experts import initial, restore as expert_restore
from issue_fine_query import FineQueryIssuer
from issue_forecast_stress import audit
from run_innovations import read_json
from train_prefix import configure

SINGLE = ("conditioned","motion_fingerprint","clock_only")
LEGAL = (*SINGLE,"conditioned_fractional",*EXPERTS)


class ContextIssuer(FineQueryIssuer):
    def __init__(self, fold, modes):
        super().__init__(fold, ())
        self.context_heads = {}
        reference = ROOT/"fits"/"42"
        stats = reference/f"stats_{fold}.json"
        assert sha_file(stats) == read_json(reference/"receipt.json")["products"][stats.name]
        self.standard = read_json(stats)
        self.forecast_weights.update(observation_stats=sha_file(stats),issuer_code=sha_file(__file__))
        for arm in modes:
            assert arm in LEGAL
            expert = arm in EXPERTS
            root = ROOT/"expert_fits"/"42" if expert else ROOT/"risk_fits" if arm.endswith("_fractional") else reference
            path = root/str(fold)/arm
            assert sha_file(path/"receipt.json") == read_json(root/"receipt.json")["fits"][f"{fold}/{arm}"]
            model = expert_restore(path,480,initial(fold)) if expert else single_restore(path,480)
            self.context_heads[arm] = model
            self.forecast_weights[arm] = sha_file(path/"step480.pt")

    @torch.inference_mode()
    def fields_and_context(self, data):
        standard = tuple(data.past.new_tensor(self.standard[k]) for k in ("center","scale"))
        descriptor = describe(data.past,data.sound,data.movement)
        item = prepare(design(data)["fine_actual"],descriptor,standard)
        result = {}
        for name, model in self.context_heads.items():
            if name in EXPERTS:
                q = expert_predict(model,item,name)[0]
            else:
                q = single_predict(model,item,name.replace("_fractional",""))[0]
            result[name] = q.cpu()
        return result

    def field(self, panel, packet):
        prediction, = self.fields_and_context(self.prepare_fields(panel,packet)).values()
        return prediction


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--arm",choices=LEGAL,default="expert_aligned")
    cli.add_argument("--fold",type=int,choices=(0,1,2),default=0)
    cli.add_argument("--rate",type=int,choices=(1,2))
    cli.add_argument("--input",type=Path)
    cli.add_argument("--output",type=Path)
    cli.add_argument("--audit",action="store_true")
    a = cli.parse_args()
    if not a.audit and (a.input is None or a.rate is None or a.output is None or a.output.exists()):
        cli.error("Supply one observed physical window, its cadence, and an unused forecast path.")
    configure()
    torch.backends.cuda.matmul.allow_tf32 = False
    model = ContextIssuer(a.fold,(a.arm,))
    if a.audit:
        a.seed,a.step,a.role = 42,480,"measured"
        audit(model,a,ROOT/"online")
    else:
        arr = np.load(a.input,allow_pickle=False)
        if arr.shape != (2,20,32,64) or not np.isfinite(arr).all():
            cli.error("Expected a finite physical velocity array with shape (2,20,32,64).")
        x = torch.as_tensor(arr,dtype=torch.float32,device="cuda").unsqueeze(0)
        result = model.correct(x,a.rate,*model.single_issue(x,a.rate))
        with a.output.open("xb") as stream:
            np.save(stream,result[0].numpy(),allow_pickle=False)
