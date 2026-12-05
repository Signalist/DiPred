"""Target-free amplitude/shape decomposition of two fixed mesh-scored spatial heads."""
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from diagnose import HERE,REV,stream,device,load_reverse,center_net,residual_image,SpatialRepair

def projection(diff,delta,mode):
    dims=(1,2,3,4) if mode=='window' else (1,3,4)
    # The two components share one coefficient per (window or lead).
    numer=(delta*diff).sum(dims,keepdim=True);den=delta.square().sum(dims,keepdim=True)
    return torch.where(den>0,numer/den.clamp_min(1e-40),torch.zeros_like(numer))*delta

@torch.no_grad()
def run(roles):
    device();reverse=load_reverse('expanded');center=center_net('signed')
    nets={}
    for a in ('signed','none'):
        n=SpatialRepair(a).cuda().eval()
        n.load_state_dict(torch.load(REV/f'spatial_{a}_42_1200.pt',map_location='cpu')['weights'])
        nets[a]=n
    for r in roles:
        records=[]
        for x,z,target,rows in stream(r):
            c=center(x,z);aux=residual_image(x,z,reverse,'signed')
            p=nets['signed'](x,z,aux,c).double()
            plain=nets['none'](x,z,aux,c).double()
            delta=plain-c.double();diff=p-plain
            for mode in ('window','lead'):
                shape_adjust=projection(diff,delta,mode)
                orthogonal=diff-shape_adjust
                out={'plain':plain,'signed':p,'amplitude_only':plain+shape_adjust,'shape_only':plain+orthogonal}
                # Forecasts are fixed before computing any truth-dependent quantity.
                y=target.double()
                errs={k:(v-y).square().mean((1,3,4)) for k,v in out.items()}
                rawerr=errs['plain']-errs['signed']-(errs['plain']-errs['amplitude_only'])-(errs['plain']-errs['shape_only'])
                check=rawerr if mode=='lead' else rawerr.mean(1)
                if abs(check).max()>1e-10:raise RuntimeError('Orthogonal decomposition failed')
                rel=shape_adjust.square().mean((1,3,4));tot=diff.square().mean((1,3,4))
                for j,row in enumerate(rows):
                    for k in range(20):
                        records.append(dict(row,role=r,mode=mode,lead=k+1,amplitude_energy=float(rel[j,k]),difference_energy=float(tot[j,k]),**{tag:float(vals[j,k]) for tag,vals in errs.items()}))
        if records:
            d=pd.DataFrame(records);d.to_csv(HERE/f'{r}_amplitude_leads.csv.gz',index=False)
            cols=['plain','signed','amplitude_only','shape_only','amplitude_energy','difference_energy']
            summary=d.groupby(['domain','mode','file'])[cols].mean().groupby(['domain','mode']).mean()
            for k in ('signed','amplitude_only','shape_only'):
                summary[k+'_gain_pp']=100*(1-summary[k]/summary.plain)
            summary['amplitude_energy_share_pct']=100*summary.amplitude_energy/summary.difference_energy
            summary.to_csv(HERE/f'{r}_amplitude.csv')
            print(r,len(d),flush=True)
if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('roles',nargs='+');run(p.parse_args().roles)
