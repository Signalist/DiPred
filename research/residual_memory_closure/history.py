"""Replay the published 811/9843 failure at its original batch shape after the new selection is frozen."""
import pandas as pd
import numpy as np
import torch
from research.temporal_residual.evaluation import load_block,origins,fingerprint
from research.residual_autoresearch.deploy import Predictor as Published
from research.residual_autoresearch.record import OUT as OLD
from .common import OUT,job
from .deploy import Predictor
from .lock import verify


def rms(x):
    return x.double().square().mean().sqrt().item()


@torch.inference_mode()
def main():
    verify()
    ids=origins("cylinder")
    path=OLD/"legal/cylinder_unobserved_J-G_811_520.npz"
    receipts=np.load(path)["receipts"]
    rows=[]
    with job("H-811-9843","old-J-G-811-520","historic-diagnostic",
             dict(task="unobserved",geometry="cylinder",fit=False,seed=811,simple=7),36) as cost:
        old=Published("J-G",811,520,"unobserved")
        base=Predictor("unobserved","REF",719)
        for i in range(0,len(ids),8):
            batch=ids[i:i+8]
            targets=[k for k,r in enumerate(batch) if r["file"]=="9843_0.5.h5"]
            if not targets:continue
            h=load_block(batch,0);old.reset(h);base.reset(h)
            saved={}
            def capture(module,args):
                saved["h"]=args[1];saved["conditional"]=args[3]
            def gate(module,args,result):
                saved["gate"]=result
            handles=[old.head.register_forward_pre_hook(capture),old.head.gate.register_forward_hook(gate)]
            forecasts=[]
            for j in range(9):
                q=old.issue();u=base.issue()
                assert fingerprint(q)==receipts[(i//8)*9+j,3]
                forecasts.append((q,u,dict(saved)))
            for handle in handles:handle.remove()
            for j,(q,u,info) in enumerate(forecasts):
                y=load_block(batch,j+1);p=info["conditional"]
                for k in targets:
                    out=q[k];true=y[k];inp=info["h"][k]
                    for label,v in [("published",out),("foundation_on_published_history",p[k]),("foundation_own_rollout",u[k])]:
                        e=v-true
                        rows.append(dict(file=batch[k]["file"],start=batch[k]["start"],block=j+1,method=label,
                            mse=rms(e)**2,dynamic=rms(e-e.mean(1,keepdim=True))**2,power=rms(v-v.mean(1,keepdim=True))**2,
                            reference_power=rms(true-true.mean(1,keepdim=True))**2,issued_max=float(v.abs().max()),
                            increment_rms=rms(out-p[k]),input_temporal_rms=rms(inp-inp.mean(1,keepdim=True)),
                            gate_saturated=float((info["gate"][k].tanh().abs()>.95).float().mean())))
        assert rows,"9843 case missing"
        dest=OUT/"historic-811-9843.csv";pd.DataFrame(rows).to_csv(dest,index=False)
        cost.update(calls=old.native.calls+base.native.calls,result=dest.name)
if __name__=="__main__":main()
