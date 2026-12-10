"""Distinguish field norm vs direction, and window-stable vs time-varying offsets."""
import torch
import pandas as pd
from geometry import ROOT,ROLES,baselines,panel,split,correction

@torch.inference_mode()
def run():
    models=baselines()
    for role in ROLES:
        p=panel(role,models)
        rows=[]
        labs=torch.load(ROOT/f'oracle_{role}.pt',map_location='cuda')
        for i in range(0,len(p['rows']),12):
            sl=slice(i,i+12)
            mean=p['b'][sl]-p['field'][sl]
            y=p['y'][sl]
            target=split(y-mean)
            for base in ('b','simple','direct'):
                b=p[base][sl]
                w=split(b-mean)
                r=split(y-b)
                mse=r.square().mean((-1,-2,-3))
                norms=[v.square().mean((-1,-2,-3)).sqrt() for v in (w,target)]
                radial=(norms[0]-norms[1]).square()
                angle=2*(norms[0]*norms[1]-(w*target).mean((-1,-2,-3)))
                torch.testing.assert_close(radial+angle,mse,atol=1e-9,rtol=5e-5)
                # Leave-first unchanged for the two prior-label diagnostics.
                measures=dict(mse=mse,radial=radial,direction=angle,
                    true_fluct=norms[1].square(),pred_fluct=norms[0].square())
                for arm in ('shift','gain'):
                    q=labs[base+'_'+arm][sl]
                    for k,params in [('oracle',q),('previous',torch.cat((q[:,:1]*0,q[:,:-1]),1)),
                                     ('first',torch.cat((q[:,:1]*0,q[:,:1].expand_as(q[:,1:])),1)),
                                     ('reverse',-q)]:
                        d=split(correction(p['field'][sl],params,arm))
                        measures[arm+'_'+k]=(r-d).square().mean((-1,-2,-3))
                data=torch.stack(list(measures.values()),-1).cpu().numpy()
                for row,values in zip(p['rows'][sl],data):
                    for t,tiles in enumerate(values):
                        rows.extend((row['file'],row['origin'],row['re'],t+1,iy,ix,base,*tiles[iy,ix])
                                    for iy in range(2) for ix in range(2))
        pd.DataFrame(rows,columns=['file','origin','re','lead','tile_y','tile_x','base',*measures]).to_csv(ROOT/f'decomposition_{role}.csv.gz',index=False)
        print(role,len(rows),flush=True)
if __name__=='__main__':run()
