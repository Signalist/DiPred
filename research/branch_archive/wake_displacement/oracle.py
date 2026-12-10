import numpy as np
import pandas as pd
import torch
from geometry import ROOT,ROLES,GRID,baselines,panel,split,shift,correction,dump

@torch.no_grad()
def actions(field,res):
    z=split(field)
    errors={k:split(r) for k,r in res.items()}
    norms={k:r.square().mean((-1,-2,-3)) for k,r in errors.items()}
    costs={(k,m):[] for k in errors for m in ('shift','gain')}
    for dx,dy in GRID:
        ds=split(shift(field,dx,dy)-field)
        dg=z*z.new_tensor([dx/2,dy/2])[:,None,None]
        for m,d in [('shift',ds),('gain',dg)]:
            for k,r in errors.items():
                costs[k,m].append((r-d).square().mean((-1,-2,-3)))
    return {k:torch.stack(v,-1) for k,v in costs.items()},norms

def run():
    models=baselines()
    for role in ROLES:
        p=panel(role,models)
        logs=[]
        labels={}
        for i in range(0,len(p['rows']),8):
            sl=slice(i,i+8)
            res={k:p['y'][sl]-p[k][sl] for k in ('b','simple','direct')}
            costs,norms=actions(p['field'][sl],res)
            grid=p['field'].new_tensor(GRID)/2
            for (base,kind),v in costs.items():
                mse,index=v.min(-1)
                # Prefer identity on an exact tie, including zero-field regions.
                index=torch.where(v[...,12]==mse,torch.full_like(index,12),index)
                q=grid[index]
                delta=correction(p['field'][sl],q,kind)
                actual=split(res[base]-delta).square().mean((-1,-2,-3))
                torch.testing.assert_close(actual,mse,rtol=1e-5,atol=1e-10)
                labels.setdefault(base+'_'+kind,[]).append(q.cpu())
                array=torch.stack((norms[base],mse,q[...,0],q[...,1]),-1).cpu().numpy()
                for row,values in zip(p['rows'][sl],array):
                    for t,tiles in enumerate(values):
                        logs.extend((row['file'],row['origin'],row['re'],t+1,iy,ix,base,kind,*tiles[iy,ix])
                                    for iy in range(2) for ix in range(2))
        torch.save({k:torch.cat(v) for k,v in labels.items()},ROOT/f'oracle_{role}.pt')
        df=pd.DataFrame(logs,columns=['file','origin','re','lead','tile_y','tile_x','base','kind','error','oracle_error','q_x','q_y'])
        df.to_csv(ROOT/f'oracle_{role}.csv.gz',index=False)
        avg=df.groupby(['base','kind','file'])[['error','oracle_error']].mean().groupby(['base','kind']).mean()
        print(role,(100*(1-avg.oracle_error/avg.error)).round(2).to_dict(),flush=True)
if __name__=='__main__':run()
