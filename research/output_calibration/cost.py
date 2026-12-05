"""Synchronized batch-one timings of the actual issue and reveal interfaces."""
import time
from .design import *
from .calibrator import Calibrator
from research.identified_state.model import identify
from research.identified_state.score import delta_field


def benchmark():
    seed=42;name=files('selection',seed)[0]
    m,raw=fields('selection',name,seed);q=m[(m.k==2)&(m.arm=='map')].iloc[0]
    p=snap('selection',name,2);args=issue_args(p);r=gpu(raw[int(q.offset)])[None];y=gpu(np.load(p.with_name('2-label.npy')))
    rows=[];nets=models(seed)
    for arm in ('linear','cosa','cross','mean','gain','separate','transported','recursive','prior'):
        times=[];dynamic=arm in ('linear','cosa','cross')
        if dynamic:z=torch.ones(1,nets[arm].rank,device=w.DEVICE)
        else:obj=Calibrator(arm,seed)
        for i in range(55):
            w.sync();t0=time.perf_counter()
            if dynamic:
                x,t=feature(args,r);ff=w.flat(r).transpose(1,2).flatten(2);fac=nets[arm](x,t,ff);v=r+delta_field(fac.apply(z))
            else:v=obj.issue(args,r)
            w.sync();t1=time.perf_counter()
            if dynamic:
                e=w.flat(y-r).transpose(1,2).flatten(2)/SCALE;z=identify(fac.gram(),fac.rhs(e),.1).float()
            else:obj.reveal(y)
            w.sync();t2=time.perf_counter()
            if i>=5:times.append([(t1-t0)*1000,(t2-t1)*1000])
        med=np.median(times,0);size=4*nets[arm].rank if dynamic else obj.state.nbytes
        # Memory is needed across reveals only by discounted estimation.
        stored=size if arm!='recursive' else size+obj.memory.g.nbytes+obj.memory.h.nbytes
        rows.append(dict(arm=arm,issue_ms=med[0],reveal_ms=med[1],coefficient_bytes=size,active_filter_bytes=stored,
                         shared_prior_params=16 if arm=='prior' else 0,repetitions=50))
    pd.DataFrame(rows).to_csv(OUT/'cost.csv',index=False)


if __name__=='__main__':
    w.setup()
    with torch.no_grad():benchmark()
