"""Compare standalone issuance and cached forward for two registered windows."""

from dynamic_corrector import forecast, package, restore

from time import perf_counter

import numpy as np
import pandas as pd
import torch

from context_data import load_groups, subset
from episode_data import Support
from fit_dynamic import HERE, setup
from fit_phase import save, trusted
from issue_dynamic import issue
from kinematics_data import digest
from revision_data import ReferenceIssue

OUT = HERE/"online"


@torch.inference_mode()
def run():
    _,[(rows,fields)],fixed,data = load_groups(with_shear=False)
    shared,aux = ReferenceIssue(),Support()
    locations,results = [],[]
    weight = HERE/"fits_42_480"/"state4"/"step480.pt"
    trusted(weight.parent,weight.name)
    for domain in ("rayleigh_benard","source"):
        idx = np.flatnonzero(rows.domain.eq(domain) & rows.panel.eq("activity"))[:1]
        group,d = subset(rows,fields,idx)
        case = group.iloc[0]
        pack = package(group,{k:v for k,v in d.items() if k!="y"},fixed["anchor"])
        cache = forecast(restore(weight,pack),pack,"state4")
        online,n,t = issue(d["x"],int(case.rate),"state4",weight,shared,aux)
        assert n==4
        diff = (online-cache).square().mean().sqrt().item()
        rel = diff/max(cache.square().mean().sqrt().item(),1e-5)
        assert rel<.002
        results.append(dict(domain=domain,file=case.file,member=case.member,origin=case.origin,
                            rate=case.rate,denoises=n,rms=diff,rms_relative=rel,seconds=t))
        locations.append((case,pack))
    case,pack = locations[0]
    timings = []
    index = torch.tensor([0],device=pack.base.device)
    for arm in ("parallel","state1","state4","state4_shuffled"):
        path = weight.parents[1]/arm/weight.name
        trusted(path.parent,path.name)
        model = restore(path,pack)
        for _ in range(20):
            model(pack,index,arm)
        torch.cuda.synchronize()
        for rep in range(24):
            start = perf_counter()
            for _ in range(6):
                model(pack,index,arm)
            torch.cuda.synchronize()
            timings.append(dict(arm=arm,repeat=rep,ms_per_call=(perf_counter()-start)*1000/6,
                                parameters=sum(q.numel() for q in model.parameters())))
    OUT.mkdir(exist_ok=True)
    pd.DataFrame(results).to_csv(OUT/"online.csv",index=False)
    pd.DataFrame(timings).to_csv(OUT/"head_time.csv",index=False)
    save(OUT,data=data,code=digest(HERE/"verify_online.py"),issue=digest(HERE/"issue_dynamic.py"),
         weights=digest(weight),benchmark_input=case.input_sha256,device=torch.cuda.get_device_name(),
         new_native_denoises=sum(q["denoises"] for q in results),new_confirmation_opened=0)
    print(pd.DataFrame(results).to_string(index=False))


if __name__=="__main__":
    setup()
    run()
