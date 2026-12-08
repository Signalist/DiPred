"""Conditional historical-observation sensitivity on an identical spatial grid for every origin."""
import numpy as np
import pandas as pd
import torch
from .model import inputs, Projection
from .fit import OUT, tapes

@torch.no_grad()
def run():
    torch.set_num_threads(2)
    results=[]
    for proto in 'AB':
        nets={}
        for arm in ('coupled','direct'):
            for seed in (42,7,109):
                net=Projection(arm)
                net.load_state_dict(torch.load(OUT/f'{proto}-{arm}-{seed}.pt',map_location='cpu'))
                nets[arm,seed]=net.eval()
        for role in ('selection','locked12','historical22','cylinder7'):
            seq,rows,pair=tapes(role,proto)
            h=seq[:,:,:20]
            r=torch.zeros_like(h)
            for j in range(9):
                b,p=pair[:,j].unbind(1)
                c,x=inputs(h,b,p,r,j)
                # Fixed 8 × 8 grid in original index coordinates. All windows are retained.
                c=c.reshape(len(h),32,64,-1)[:,::4,::8].reshape(-1,c.shape[-1])
                for (arm,seed),net in nets.items():
                    _,d,g=net.maps(c)
                    _,s,vh=torch.linalg.svd(d.double(),full_matrices=False)
                    gain=s if arm=='direct' else s/(1+s.square())
                    ek=gain.amax(1)
                    full=torch.linalg.svdvals((g.double() @ vh.mH)*gain[:,None]).amax(1)
                    for i,(a,z) in enumerate(zip(ek.reshape(len(h),-1),full.reshape(len(h),-1))):
                        vals=[v.item() for v in (a.median(),a.max(),z.median(),z.max())]
                        results.append([role,proto,arm,seed,rows[i]['file'],rows[i]['start'],j+1,*vals])
                h=seq[:,:,20*j+20:20*j+40] if proto=='B' else p
                r=h-b
            print(role,proto,flush=True)
    d=pd.DataFrame(results,columns=['role','protocol','arm','seed','file','start','block',
        'encoder_median','encoder_max','field_median','field_max'])
    d.to_csv(OUT/'conditional-sensitivity.csv.gz',index=False)

if __name__=='__main__':
    run()
