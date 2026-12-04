import time
import numpy as np
import pandas as pd
from .predict import Forecast
from .core import *
from .score import TRAINED
from .data import measured

@torch.no_grad()
def main(repeat_timing=False):
    configure();rows=[];checks=[]
    h,y,meta=measured('selection',200 if repeat_timing else 600)
    # Match the scoring batch for raw numerical comparison and verify all prefix identities.
    x=h[:6].cuda();y=y[:6].cuda()
    for k in ('native','simple','mean318','detach318','archived_direct','corr',*TRAINED):
        mod=Forecast(k,42)
        if not repeat_timing:
            inputs=[]
            tap=mod.native.register_forward_pre_hook(lambda _,args:inputs.append(args[0].clone()))
            out=mod(x,600)
            tap.remove()
            assert len(inputs)==30
            for j,seen in enumerate(inputs):
                expected=x if j==0 else out[:,:,20*(j-1):20*j]
                torch.testing.assert_close(seen,expected,atol=0,rtol=0)
            for horizon in (20,100,200,400):
                z=mod(x,horizon);torch.testing.assert_close(z,out[:,:,:horizon],atol=0,rtol=0)
            obs=pd.read_csv(OUT/'frames'/f'selection-{k}-42.csv.gz')
            vals=((out-y.transpose(1,2).flatten(2,3)).square().mean((-1,-2))).cpu().numpy()
            maxerr=0.
            for i,r in enumerate(meta[:6]):
                q=obs[(obs.file==r['file'])&(obs.start==r['start'])].sort_values(['channel','lead'])
                v=q.mse.to_numpy().reshape(2,600);maxerr=max(maxerr,abs(vals[i]-v).max())
            assert maxerr<2e-8,(k,maxerr)
            checks.append(dict(method=k,seed=42,verified_prefixes=[20,100,200,400,600],feedback_calls=len(inputs),raw_mse_max_diff=float(maxerr)))
        mac=[0];hooks=[]
        def count(layer,_,output):mac[0]+=output.numel()*(layer.weight.numel()//layer.weight.shape[0])
        for layer in mod.modules():
            if isinstance(layer,(nn.Conv2d,nn.Conv3d,nn.Linear)):hooks.append(layer.register_forward_hook(count))
        before=mod.native.calls;mod(x[:1],200);calls=mod.native.calls-before
        for t in hooks:t.remove()
        times=[]
        for _ in range(3):
            torch.cuda.synchronize();start=time.perf_counter();mod(x[:1],200);torch.cuda.synchronize()
            times.append(1000*(time.perf_counter()-start))
        rows.append(dict(method=k,total_params=sum(p.numel() for p in mod.parameters()),native_calls=calls,
            denoiser_calls=4*calls,conv_linear_macs=mac[0],batch=1,median_ms=np.median(times),min_ms=min(times),max_ms=max(times),
            device=torch.cuda.get_device_name()))
    filename='inference-cost-repeat.csv' if repeat_timing else 'inference-cost.csv'
    pd.DataFrame(rows).to_csv(OUT/filename,index=False)
    if repeat_timing:return
    write_json(OUT/'entrypoint-check.json',checks)
    records=[dict(json.loads(p.read_text()),method=p.stem.split('-')[1],seed=int(p.stem.split('-')[2])) for p in sorted(OUT.glob('cost-*.json'))]
    pd.DataFrame(records).to_csv(OUT/'training-cost.csv',index=False)
if __name__=='__main__':
    import sys
    main('--repeat-timing' in sys.argv)
