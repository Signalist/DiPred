"""Check whether bilinear interpolation rather than directed displacement explains fit."""
import math
import pandas as pd
import torch
from geometry import ROOT,ROLES,baselines,panel,split,shift

def moved(field,dx,dy):
    x,y=math.floor(dx),math.floor(dy)
    fx,fy=dx-x,dy-y
    lo=shift(field,x,y)*(1-fx)+shift(field,x+1,y)*fx
    hi=shift(field,x,y+1)*(1-fx)+shift(field,x+1,y+1)*fx
    return lo*(1-fy)+hi*fy

@torch.no_grad()
def run():
    base=baselines()
    rows=[]
    for role in ROLES[1:]:
        p=panel(role,base)
        for i in range(0,len(p['rows']),8):
            sl=slice(i,i+8)
            w=p['field'][sl]
            residual={a:split(p['y'][sl]-p[a][sl]) for a in ('b','direct')}
            errs={a:r.square().mean((-1,-2,-3)) for a,r in residual.items()}
            best={(a,k):err.clone() for a,err in errs.items() for k in ('halfgrid','odd','even')}
            for u in range(-4,5):
                for v in range(-4,5):
                    plus=split(moved(w,u/2,v/2)-w)
                    minus=split(moved(w,-u/2,-v/2)-w)
                    for k,delta in [('halfgrid',plus),('even',(plus+minus)/2),('odd',(plus-minus)/2)]:
                        for a,r in residual.items():
                            best[a,k]=torch.minimum(best[a,k],(r-delta).square().mean((-1,-2,-3)))
            for a,e in errs.items():
                values=torch.stack([e,*[best[a,k] for k in ('halfgrid','odd','even')]],-1).cpu().numpy()
                for row,leads in zip(p['rows'][sl],values):
                    rows.extend((role,row['file'],row['origin'],row['re'],t+1,iy,ix,a,*leads[t,iy,ix])
                                for t in range(20) for iy in range(2) for ix in range(2))
    pd.DataFrame(rows,columns=['split','file','origin','re','lead','tile_y','tile_x','base','error',
                                'halfgrid','odd','even']).to_csv(ROOT/'subpixel.csv.gz',index=False)
if __name__=='__main__':run()
