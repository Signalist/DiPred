"""Sensitivity to displacement radius, amplitude bounds, and coupled errors."""
import pandas as pd
import torch
from geometry import ROOT,ROLES,baselines,panel,split,shift

@torch.no_grad()
def run():
    models=baselines()
    output=[]
    for role in ROLES[1:]:
        p=panel(role,models)
        for i in range(0,len(p['rows']),12):
            sl=slice(i,i+12)
            wave=p['field'][sl]
            native=split(wave)
            for base in ('b','direct'):
                r=split(p['y'][sl]-p[base][sl])
                target=native+r
                original=r.square().mean((-1,-2,-3))
                position=original.clone()
                joint=original.clone()
                def gain_fit(w):
                    dot=(target*w).mean((-1,-2),keepdim=True)
                    energy=w.square().mean((-1,-2),keepdim=True)
                    gain=(dot/energy.clamp_min(1.e-20)).clamp_min(0.)
                    return (target-gain*w).square().mean((-1,-2,-3))
                scale=gain_fit(native)
                for dx in range(-4,5):
                    for dy in range(-4,5):
                        shifted=split(shift(wave,dx,dy))
                        position=torch.minimum(position,(target-shifted).square().mean((-1,-2,-3)))
                        joint=torch.minimum(joint,gain_fit(shifted))
                values=torch.stack((original,scale,position,joint),-1).cpu().numpy()
                for row,v in zip(p['rows'][sl],values):
                    output.extend((role,row['file'],row['origin'],row['re'],base,t+1,iy,ix,*v[t,iy,ix])
                                  for t in range(20) for iy in range(2) for ix in range(2))
    pd.DataFrame(output,columns=['split','file','origin','re','base','lead','tile_y','tile_x',
        'error','unbounded_positive_gain','radius4_shift','radius4_shift_plus_gain']).to_csv(ROOT/'range_check.csv.gz',index=False)
if __name__=='__main__':run()
