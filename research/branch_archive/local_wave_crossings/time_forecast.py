import json
import time
import numpy as np
import torch
from wave_model import ROOT
from wave_forecast import Forecast
from fit_state import device,load_split
from state_data import acquire,UNIT,unpack

def median_ms(fn):
    for _ in range(4): fn()
    torch.cuda.synchronize()
    elapsed=[]
    for _ in range(30):
        start=time.perf_counter()
        fn()
        torch.cuda.synchronize()
        elapsed.append((time.perf_counter()-start)*1000)
    return float(np.median(elapsed))

@torch.inference_mode()
def main():
    device()
    x=load_split('source_selection')['x'][:1].cuda()
    a=Forecast()
    def direct():
        b,s,_,_=acquire(a.native,x)
        return b+UNIT*unpack(a.direct((s-a.stats['mean'])/a.stats['scale'])[0])
    times=dict(direct=median_ms(direct),future_local=median_ms(lambda:a(x)))
    tr=Forecast('transfer','local',42)
    times['transfer_local']=median_ms(lambda:tr(x))
    short=Forecast('prefix','local',42)
    times['prefix_local']=median_ms(lambda:short(x[:,:,:8]))
    (ROOT/'timings.json').write_text(json.dumps(times,indent=2)+'\n')
if __name__=='__main__':
    main()
