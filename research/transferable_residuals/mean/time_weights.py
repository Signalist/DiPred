"""Compare once-per-fit construction of supervision weights from the same real source set."""
import csv
import time
import numpy as np
from mean_model import HERE,torch
from cross_moments import scaled,compute
from common import load
from fit_state import device
from law import Law

@torch.inference_mode()
def main():
    device();data=load('fit');law=Law('separable')
    fit=scaled(data,np.ones(len(data['rows']),dtype=bool))
    def field_scale():
        return torch.cat([law.scale(x) for x in fit[0].split(12)]).square().reciprocal()
    ops={'released_scale_forward':field_scale,'cf_file_moment':lambda:compute(fit,'cf_file')[0],
        'cf_var_moment':lambda:compute(fit,'cf_var')[0]}
    pairs=[];rng=np.random.default_rng(762)
    for rep in range(-1,5):
        for arm in rng.permutation(list(ops)):
            torch.cuda.synchronize();start=time.perf_counter()
            w=ops[arm]()
            torch.cuda.synchronize()
            if rep>=0:pairs.append(dict(rep=rep,arm=arm,seconds=time.perf_counter()-start,windows=len(fit[0])))
            del w
    with (HERE/'weight_preparation_cost.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=pairs[0]);writer.writeheader();writer.writerows(pairs)
if __name__=='__main__':main()
