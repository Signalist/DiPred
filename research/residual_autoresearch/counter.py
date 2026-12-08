"""Auxiliary 2x2 calibration interventions, after the fourth issued block only."""
import pandas as pd
import torch
from .deploy import Predictor
from .record import OUT,experiment
from research.temporal_residual.evaluation import origins,load_block

@torch.inference_mode()
def main():
    ids=origins("calibration");rows=[]
    for kind in ("J-C","J-G"):
        with experiment("Q-"+kind,kind+"-271-180","Does the learned condition distinguish measured and generated inputs at a common nominal age?",dict(seed=271,simple_seed=42,schedule="replace block 4; independently supply gate counter 0/4, foundation age fixed 4")) as stat:
            net=Predictor(kind,271,180,"unobserved")
            for off in range(0,len(ids),8):
                batch=ids[off:off+8];h=load_block(batch,0);net.reset(h)
                for _ in range(4):p=net.issue()
                truth=load_block(batch,4)
                for supplied,x in [("issued",p),("measured",truth)]:
                    base,b,_=net.base.issue(h,x,4,net.prior)
                    for count in (0,4):
                        captured=[]
                        hook=net.head.gate.register_forward_hook(lambda m,a,o:captured.append(o.detach()))
                        q=net.head(h,x,b,base,net.prior,4,q_age=count)
                        hook.remove()
                        # Only after emitting the auxiliary output is block five read.
                        e=q-load_block(batch,5);dyn=e-e.mean(2,keepdim=True)
                        for k,v in enumerate(batch):
                            rows.append((kind,v["file"],v["start"],supplied,count,float(e[k].square().mean()),
                              float(dyn[k].square().mean()),float((q[k]-base[k]).square().mean()),float(captured[0][k].square().mean())))
            stat.update(calls=net.native.calls,result="OFFLINE-counter.csv")
    pd.DataFrame(rows,columns="kind file start source count mse dynamic correction_power gate_power".split()).to_csv(OUT/"oracle"/"OFFLINE-counter.csv",index=False)

if __name__=="__main__": main()
