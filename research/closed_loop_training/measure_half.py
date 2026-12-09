"""Time the fitted CL half-window experiment and check all replayed tensors."""
import tempfile
import time
from pathlib import Path
import torch
from . import staggered
from .core import OUT,ROOT,dump

def main():
    old=torch.load(OUT/'staggered-B.pt')
    with tempfile.TemporaryDirectory(dir=ROOT/'.cache/closed-loop-training') as dest:
        staggered.OUT=Path(dest);torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize();t=time.monotonic()
        staggered.fit()
        torch.cuda.synchronize();seconds=time.monotonic()-t
        new=torch.load(Path(dest)/'staggered-B.pt')
        err=max(float((old[k]-new[k]).abs().max()) for k in old)
        assert old.keys()==new.keys() and err<1e-7
    dump(OUT/'half-fit-cost.json',dict(files=41,windows=369,fit_masks=3,arms=5,fit_samples_per_seed=369*32*64//4,
        native_auxiliary_sample_calls=41*(9+8),shared_CL7_reference_construction_calls=41*9,
        seconds_warm_CL_tape=seconds,peak_MiB=torch.cuda.max_memory_allocated()/2**20,max_weight_difference=err,
        note='All five arms and three masks fitted jointly. Wall includes loader, common auxiliary fields, moment fits and disk I/O. Registered CL tape already available.'))
if __name__=='__main__':main()
