"""Batch-one incremental detector and corrector cost on a fixed previously used source observation."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from evaluate import Suite,HERE
from fit_state import device
from issued import stream,Library
from spatial_cycle import residual_image

@torch.inference_mode()
def run():
    device();s=Suite([42],1200);obs,_=next(iter(stream('source_selection')));x,b,v=[obs[k][:1].cuda() for k in ('x','b','v')];full=Library();hist=Library(history=True);z=full(x,b,v);h=hist(x);pred=s.spatial
    z2=z[:,:,[0,1,2,3,3,2,1]];assert torch.allclose(h[:,:,:4],z2[:,:,:4],rtol=1e-5,atol=1e-8)
    aux=residual_image(x,z,s.rev,'signed');center=s.base(x,z);zero=torch.zeros_like(aux);assert torch.equal(pred['none',42](x,z,aux,center),pred['none',42](x,z,zero,center))
    acts={'seven_library_from_x_b_v':lambda:full(x,b,v),'history_library_from_x':lambda:hist(x),'affine_from_seven':lambda:s.base(x,z),'plain_no_update_from_x_b':lambda:s.plain.from_fields(x,b,v),'ridge_from_seven':lambda:s.mix['ridge'].from_fields(x,z),'logit_from_seven':lambda:s.mix['logit'].from_fields(x,z),'simple_refit_from_x_b':lambda:b+s.sf.encoder((x-s.mean)/s.sd,(b-s.mean)/s.sd)*__import__('state_data').UNIT}
    for a in ('signed','absolute','mismatch','drift','history','none'):
        def issue(arm=a):
            library=h if arm=='history' else z;fc=s.hbase(x,library) if arm=='history' else s.base(x,library)
            image=zero if arm=='none' else residual_image(x,library,s.rev,'signed' if arm not in ('drift','history') else arm)
            return pred[arm,42](x,library,image,fc)
        acts['spatial_'+a+'_from_seven']=issue
    records=[]
    for name,fn in acts.items():
        fn();torch.cuda.synchronize()
        for rep in range(6):
            start=torch.cuda.Event(enable_timing=True);end=torch.cuda.Event(enable_timing=True);start.record();p=fn();end.record();torch.cuda.synchronize();assert p.isfinite().all();records.append(dict(arm=name,replicate=rep,batch=1,cuda_ms=start.elapsed_time(end),device=torch.cuda.get_device_name()))
    t=pd.DataFrame(records);t.to_csv(HERE/'postissue_cost.csv',index=False);print(t.groupby('arm').cuda_ms.median().round(2).to_string())
if __name__=='__main__':run()
