"""Five-field diagnostics on the new physical head's actual published trajectories."""
import numpy as np
import pandas as pd
import torch
from .data import Bases,OUT,ROLES,read_cases
from .diagnostics import fields,assess_latent,record,spatial_band,AXES
from .stream import Forecast


@torch.no_grad()
def main():
    base=Bases()
    for proto in ('A','B'):
        latent=np.load(OUT/f'latent-{proto}.npz')
        models={k:tuple(torch.from_numpy(latent[k+'_'+s]).cuda() for s in ('mu','U','M')) for k in 'BRCXP'}
        for role in ROLES:
            uv,rows=read_cases(role)
            result=[]
            for i in range(0,len(uv),5):
                seq=uv[i:i+5].cuda()
                stream=Forecast(seq[:,:,:20],proto,'physical',base)
                for j in range(9):
                    p=stream.issue()
                    y=seq[:,:,20*j+20:20*j+40]
                    state=fields(stream.native,p,y)
                    for key,v in state.items():
                        target=state['R'] if key in 'RC' else y
                        z,mask=spatial_band(v.double())
                        true,_=spatial_band(target.double())
                        values=assess_latent(v,models[key])
                        for tag,band in [('low',~mask),('high',mask)]:
                            a,b=z*band,true*band
                            total=(a-b).abs().square().mean(AXES)
                            amp=(a.abs()-b.abs()).square().mean(AXES)
                            values[tag+'_amp_error']=amp
                            values[tag+'_phase_error']=total-amp
                        sub=[]
                        record(rows,i,j,sub,role,proto,**values)
                        result.extend(dict(field=key,**d) for d in sub)
                    if proto=='B':
                        stream.reveal(y)
            pd.DataFrame(result).to_csv(OUT/f'issued-{role}-{proto}.csv.gz',index=False)
            print('issued',role,proto,flush=True)

if __name__=='__main__':
    main()
