"""Compare two equally deep latent updates on the pinned physical clocks."""

from pathlib import Path

import pandas as pd
import torch
from torch.nn import functional as F

from kinematics_data import digest
from sampling_context import train_context as runner
from sampling_context.context_model import ContextCorrection
from sampling_context.score_context import METRICS, boot, gain
from sequence_model import UNIT

HERE = Path(__file__).resolve().parent
ARMS = ("equal_step","physical_step")


class ClockCorrection(ContextCorrection):
    def forward(self, observation, query, arm):
        observed = F.silu(self.history(observation))
        local = F.silu(self.local(query))
        full_window = self.full_window(local.flatten(1,2))
        memory = self.initial(torch.cat((observed,full_window),dim=1)).tanh().chunk(4,dim=1)
        encoded = self.frame(local)
        half = query[:,-1,0,0,0].reshape(-1,1,1,1)*10 if arm=="physical_step" else .5
        latent = []
        for q in encoded.unbind(2):
            working = memory[-1]
            for _ in range(2):
                goal = self.evolve(torch.cat((*memory[:-1],working),dim=1),q)
                working = working+half*(goal-working)
            latent.append(working)
            memory = (*memory[1:],working)
        state = torch.stack(latent,dim=2)
        decoder_input = torch.cat((state,local,observed.unsqueeze(2).expand_as(local)),dim=1)
        return self.output(F.silu(self.decode(decoder_input)))*UNIT,state


def score(root):
    record = runner.read_json(root/"receipt.json")
    parts = [pd.read_csv(root/arm/"physical_leads.csv.gz").assign(seed=42) for arm in ARMS]
    full = pd.concat(parts,ignore_index=True)
    f = full.loc[full.context.eq("sparse_short")].copy()
    f = f.assign(first=f.mse.where(f.lead.eq(1)),early5=f.mse.where(f.lead.le(5)),
                 late5=f.mse.where(f.lead.ge(16)))
    common=f[(f.rate.eq(1)&f.lead.mod(2).eq(0))|(f.rate.eq(2)&f.lead.le(10))]
    output = []
    for scope,p,metrics in (("whole",f,METRICS),("common_clock",common,("mse",))):
        for (panel,rate,checkpoint),values in p.groupby(["panel","rate","checkpoint"]):
            for m in metrics:
                t=values.groupby(["group","file","arm"])[m].mean().unstack("arm")
                output.append(dict(scope=scope,panel=panel,rate=rate,checkpoint=checkpoint,metric=m,
                                   **boot(t[["physical_step","equal_step"]],gain)))
    out=HERE/"paired.csv"
    pd.DataFrame(output).to_csv(out,index=False)
    runner.write(HERE/"receipt.json",dict(code=digest(Path(__file__)),protocol=digest(HERE/"PROTOCOL.md"),
        run=digest(root/"receipt.json"),paired=digest(out),seed=42,updates=2*360,
        arm_parameters={arm:details["parameters"] for arm,details in record["arms"].items()},
        control_latent_updates_per_lead=2,physical_latent_updates_per_lead=2,
        new_native_denoises=0,independent_confirmation_opened=0))
    print("Scored",len(output),"physical-clock comparisons",flush=True)


if __name__=="__main__":
    runner.RESULT = HERE/"runs"
    runner.ContextCorrection = ClockCorrection
    runner.ARMS = ARMS
    runner.main(42,("sparse_short","sparse_short"))
    score(runner.RESULT/"fixed_sparse_short_sparse_short_42")
