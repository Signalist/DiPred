"""Transfer frozen short-horizon weights to ten successive issued blocks."""
import time
import pandas as pd
import torch
from research.structured_residual.core import Native
from research.residual_mechanism.long_train import rollout
from research.residual_mechanism.long_score import measured
from research.residual_mechanism.long_data import load
from research.residual_mechanism.score import Writer
from research.residual_mechanism.train import sync
from .score import network,check_lock
from .train import CFG,OUT,DEVICE,setup


@torch.inference_mode()
def main():
    check_lock()
    folder=OUT/"long"
    folder.mkdir(exist_ok=True)
    native=Native(device=DEVICE)
    costs=[]
    for role in ("selection","assessment"):
        (h,b,y),cases=load(role)
        writer=Writer(folder/(role+"-raw.csv.gz"))
        for seed in CFG["seeds"]:
            for arm in ("Response-physical","SimpleRes-physical"):
                net=network("cross",seed,arm)
                for route in ("open","closed"):
                    calls=native.calls
                    elapsed=0.
                    for i in range(0,len(cases),4):
                        sl=slice(i,i+4)
                        a,bb,yy=(v[sl].to(DEVICE) for v in (h,b,y))
                        e=yy.double()-bb.double()
                        if seed==42 and arm=="Response-physical" and route=="open":
                            writer.add("Native",0,cases[sl],measured(e,torch.zeros_like(e)))
                        sync();t=time.perf_counter()
                        raw,z=rollout(native,net,a,bb,route)
                        sync();elapsed+=time.perf_counter()-t
                        writer.add(arm+"-"+route,seed,cases[sl],measured(e,z.double()-bb.double()))
                        if route=="closed":
                            writer.add(arm+"-inherited",seed,cases[sl],measured(e,raw.double()-bb.double()))
                            writer.add(arm+"-immediate",seed,cases[sl],measured(yy.double()-raw.double(),z.double()-raw.double()))
                    costs.append(dict(role=role,arm=arm,path=route,seed=seed,windows=len(h),seconds=elapsed,
                                      extra_backbone_batches=native.calls-calls))
            print(role,seed,flush=True)
        writer.close()
    pd.DataFrame(costs).to_csv(folder/"cost.csv",index=False)


if __name__=="__main__":
    setup()
    main()
