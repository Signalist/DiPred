"""Common-history interventions and independent-path power after predictions are sealed."""
import sys

import pandas as pd
import torch
from reliability.backbone import configure
from .data import OUT,Native
from .episode import Episode
from .evaluation import Forecast,origins,load_block,check_role,SEEDS


def power(x):
    return x.double().square().mean((1,2,3,4))


@torch.inference_mode()
def run(role):
    check_role(role)
    native=Native()
    for seed in SEEDS:
        rows=[]
        networks={k:Forecast(k,seed,native) for k in ("simple","conditioned")}
        networks.update({k:Episode(k,"unobserved",seed,native) for k in ("episode_current","episode_plain")})
        for name,net in networks.items():
            for path in (("own","simple") if name!="simple" else ("own",)):
                cases=origins(role)
                for off in range(0,len(cases),8):
                    ids=cases[off:off+8];h=load_block(ids,0)
                    if isinstance(net,Episode): net.reset(h)
                    tape=[]
                    for j in range(9):
                        p,b=net.issue(h)
                        # Same-history SimpleRes reference uses the exact native issue.
                        baseline=networks["simple"].issue(h,b)[0]
                        tape.append((p,baseline))
                        h=p if path=="own" else baseline
                    for j,(p,local) in enumerate(tape):
                        truth=load_block(ids,j+1)
                        error=truth-local
                        add=p-local
                        unit=dict(mse=power(p-truth),local_simple_mse=power(error),
                                  alignment=2*(error.double()*add.double()).mean((1,2,3,4)),update_power=power(add),
                                  field_dynamic=power(p-p.mean(2,keepdim=True)),
                                  true_dynamic=power(truth-truth.mean(2,keepdim=True)),
                                  mean_mse=power((p-truth).mean(2,keepdim=True)),
                                  increment_power=power(p.diff(dim=2)),true_increment=power(truth.diff(dim=2)))
                        for i,m in enumerate(ids):
                            rows.append(dict(file=m["file"],start=m["start"],seed=seed,method=name,path=path,
                                             block=j+1,**{k:float(v[i]) for k,v in unit.items()}))
        pd.DataFrame(rows).to_csv(OUT/f"feedback-{role}-{seed}.csv.gz",index=False)
        print(role,seed,flush=True)


if __name__=="__main__":
    configure();run(sys.argv[1])
