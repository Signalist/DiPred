"""Verify the free-angle inference entry on real, already observed input."""
from pathlib import Path

import pandas as pd
import torch

from acquire_poitiers import sha_file,write
from free_phase_fit import OUT as FIT
from issue_centres import CHOICES,load_centres,observed
from issue_spectral_phase import Issue,ROOT
from ridge_data import FOLDS,fold_arrays
from train_prefix import configure


@torch.no_grad()
def main():
    configure()
    torch.set_num_threads(4)
    results=[]
    for domain in CHOICES:
        packet,_=observed(domain)
        a=load_centres(domain)
        assert a["rows"]==packet["rows"]
        _,held=fold_arrays(packet["rows"],FOLDS[0])
        rate=2
        j=next(k for k in held if packet["rows"][k]["rate"]==rate)
        q=slice(j,j+1)
        x=packet["x"][q].cuda().contiguous()
        up=packet["shared"]["strong_state_history"][q].cuda()
        p=torch.stack([c["strict_full"][q] for c in packet["pred"].values()]).mean(0).cuda()
        for use in (True,False):
            m=Issue(0,domain,use,True)
            b=packet["shared"]["native"][q].cuda() if use else p
            if domain=="measured":
                h=a["anchor"][q].cuda()
                v=h+a["mean_native" if use else "mean_history"][q].cuda()
            else:
                v=h=p
            direct=m(x,rate)
            archived=m.read(x,h,b,up,v,rate)
            e=(direct-archived).abs()
            results.append(dict(domain=domain,arm=m.arm,rate=rate,file=packet["rows"][j]["file"],
                                denoises=len(m.steps),elapsed_ms=m.millis,rms=e.square().mean().sqrt().item(),peak=e.max().item()))
    t=pd.DataFrame(results)
    assert len(t)==4 and sorted(t.denoises.tolist())==[0,0,4,4] and t.rms.lt(8e-5).all()
    out=ROOT/"online_free.csv"
    t.to_csv(out,index=False)
    write(ROOT/"online_free.json",dict(code=sha_file(Path(__file__)),fits=sha_file(FIT/"receipt.json"),
          table=sha_file(out),target_reads=0,new_native_denoises=int(t.denoises.sum())))
    print(t.to_string(index=False),flush=True)


if __name__=="__main__":
    main()
