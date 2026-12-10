"""Quantify near-repeated input flows using field distances without consulting any model outcome."""
from itertools import combinations
import json,hashlib
import h5py,numpy as np,pandas as pd,torch
from panel_data import ROOT,WELL,verified
from torch.nn import functional as F
def main():
    plan=json.loads((ROOT/'well_reservation.json').read_text());arr={}
    for ph in ('confirmation','replication'):
        verified(ph)
        for r in plan['panels'][ph]:
            with h5py.File(WELL/'data/test'/r['file']) as f:
                v=f['t1_fields/velocity']
                a=np.concatenate([F.avg_pool2d(torch.from_numpy(v[r['member'],t:t+5]).permute(0,3,2,1).contiguous(),(16,4)).numpy() for t in range(0,200,5)])
            arr[(ph,r['file'],r['member'])]=a
    out=[]
    for (ka,a),(kb,b) in combinations(arr.items(),2):
        dif=(a-b).astype('float64')**2;ref=(a.astype('float64')**2+b.astype('float64')**2)/2
        mean,dyn=[],[]
        for prefix,sl in [('first20',slice(0,20)),('last20',slice(180,200)),('full',slice(None))]:
            d=dif[sl];r=ref[sl];x=a[sl];y=b[sl]
            den=(np.mean((x-x.mean(0))**2)+np.mean((y-y.mean(0))**2))/2
            mean.append(float(np.sqrt(d.mean()/r.mean())));dyn.append(float(np.sqrt(d.mean()/max(den,1e-30))))
        eq=np.all(a==b,axis=(1,2,3))
        out.append(dict(phase=ka[0],file=ka[1],member=ka[2],other_phase=kb[0],other_file=kb[1],other_member=kb[2],equal_times=json.dumps(np.where(eq)[0].tolist()),simultaneous_equal=eq.sum(),rms_over_speed_first20=mean[0],rms_over_speed_last20=mean[1],rms_over_speed_full=mean[2],rms_over_fluct_first20=dyn[0],rms_over_fluct_last20=dyn[1],rms_over_fluct_full=dyn[2]))
    tab=pd.DataFrame(out);tab.to_csv(ROOT/'well_near_trajectory.csv',index=False)
    print(tab.sort_values('rms_over_speed_full').head(8)[['phase','file','other_file','simultaneous_equal','rms_over_speed_first20','rms_over_speed_last20','rms_over_speed_full']].to_string(index=False))
if __name__=='__main__':main()
