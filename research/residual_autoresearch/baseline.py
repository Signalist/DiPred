"""Replay source calibration issues without touching confirmation outcomes."""
import numpy as np
import torch
from research.observable_dynamics.score import net_for,issue,measures
from research.observable_dynamics.common import OUT as OLD, panel,Native
from research.temporal_residual.evaluation import origins,load_block
from .record import OUT,write,experiment

@torch.inference_mode()
def main():
    h,b,y,meta=panel("calibration")
    native=Native();rows=[]
    with experiment("B0","8493ce16","Reproduce the archived forecast on source files",{"seed":42}) as stat:
        for task,names in [("short",["raw","simple","tile16_phase"]),("unobserved",["episode_plain","age-learned"]),("lttta",["episode_pooled_prior","spectral-plain"])]:
            for name in names:
                ids=origins("calibration")[:8]
                x=h[:8] if task=="short" else load_block(ids,0)
                net=net_for(name,task,42,native)
                if hasattr(net,"reset"): net.reset(x)
                fields=[]
                for j in range(1 if task=="short" else 9):
                    p,_=issue(net,task,x,b[:8] if task=="short" else None)
                    fields.append(p)
                    if task=="lttta":
                        truth=load_block(ids,j+1)
                        measures(p,truth)
                        if hasattr(net,"reveal"): net.reveal(truth)
                        x=truth
                    else:x=p
                sample=np.stack([measures(v,y[:8] if task=="short" else load_block(ids,i+1))[0] for i,v in enumerate(fields)],1)
                path=OLD/f"score_calibration_{task}_{name}_42.npz"
                archived=np.load(path)["frame"][:8] if path.exists() else None
                if archived is not None: np.testing.assert_allclose(sample,archived,rtol=2e-5,atol=1e-10)
                rows.append(dict(name=name,task=task,first_batch_mse=float(sample[...,0].mean()),matched_archive=archived is not None))
        stat.update(calls=native.calls,result="baseline.json")
        write(OUT/"baseline.json",rows)
if __name__=="__main__":main()
