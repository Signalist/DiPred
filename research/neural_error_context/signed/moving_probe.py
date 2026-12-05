"""Source falsification of transportable signed errors after accounting for observed motion."""
import argparse,json
from paths import HERE
from operator_net import torch,F,scale
from coherent import CoherentOperator
from issue_signed import load_net
from data_src import prepare
from fit_state import device,probability
import numpy as np,pandas as pd

def image_flow(x):
    x=x-x.mean(2,keepdim=True);mid=(x[:,:,1:]+x[:,:,:-1])/2;dt=x.diff(dim=2);a=F.pad(mid,(1,1,1,1,0,0),mode='replicate');gx=(a[...,1:-1,2:]-a[...,1:-1,:-2])/2;gy=(a[...,2:,1:-1]-a[...,:-2,1:-1])/2
    def smooth(p):return F.avg_pool2d(F.pad(p.mean((1,2))[:,None],(3,3,3,3),mode='replicate'),7,1)[:,0]
    xx,yy,xy,xt,yt=[smooth(v) for v in (gx*gx,gy*gy,gx*gy,gx*dt,gy*dt)];ridge=.05*(xx+yy)+1e-12;xx=xx+ridge;yy=yy+ridge;det=(xx*yy-xy.square()).clamp_min(1.e-24)
    return torch.stack([(xy*yt-yy*xt)/det,(xy*xt-xx*yt)/det],-1).clamp(-2,2)

@torch.no_grad()
def setup(x,q,h,proxy,gate):
    m,s=scale(x);p,e,r=proxy.observed(x,m,s);static=e.permute(0,1,3,2,4,5).flatten(1,2);raw=r.permute(0,1,3,2,4,5).flatten(1,2);return s,p,gate(x,q,h),static,raw,image_flow(x)

def matrices(e,r,flow,sub):
    b,k,c,height,width=e.shape;ys,xs=torch.meshgrid(torch.arange(height,device=e.device),torch.arange(width,device=e.device),indexing='ij');grid=torch.stack([xs,ys],-1)[None,None,None]
    offsets=20+torch.arange(1,21,device=e.device)[:,None]-(torch.tensor([8,11,14],device=e.device)[:,None]+torch.tensor([1,3,6],device=e.device)).flatten()[None]
    grid=grid-flow[:,None,None]*offsets[None,:,:,None,None,None];grid=grid[:, :, :, sub[0]::sub[2],sub[1]::sub[2]]
    grid=grid*grid.new_tensor([2/(width-1),2/(height-1)])-1
    def warped(v):
        src=v[:,None].expand(-1,20,-1,-1,-1,-1).flatten(0,2);z=F.grid_sample(src,grid.flatten(0,2),mode='bilinear',padding_mode='border',align_corners=True);return z.reshape(b,20,k*c,*z.shape[-2:])
    def prepare(a):return a.asinh().flatten(-2).transpose(-1,-2).double()
    static=e[:,:,:,:,sub[1]::sub[2]][:,:,:,sub[0]::sub[2]].flatten(1,2)[:,None].expand(-1,20,-1,-1,-1)
    return dict(static=prepare(static),advected=prepare(warped(e)),raw=prepare(warped(r)),square=prepare(warped(e.square())))
@torch.no_grad()
def main():
    device();proxy=CoherentOperator('proxy_signed').cuda().eval();gate=load_net('gate_only_42_900');grams={};targets={};rows=[];coef={};motion=[]
    for role in ['fit','source_selection']:
        inp=prepare(role);w=torch.as_tensor(probability(inp['rows']),device='cuda',dtype=torch.double)
        for k,(kind,arr) in enumerate(inp['views'].items()):
            for i in range(0,len(w),6):
                sl=slice(i,i+6);x,q,y,h=[a[sl].cuda() for a in arr];s,p,g,e,r,fl=setup(x,q,h,proxy,gate);sub=((i//6)%4,((i//6)//4)%4,4) if role=='fit' else (0,0,1)
                A=matrices(e,r,fl,sub);uu=(x-x.mean(2,keepdim=True)).square().flatten(1).mean(1)+4e-6;ww=(w[sl]/uu.double()*(.5 if k==0 else .25))[:,None,None,None]
                for j,meta in enumerate(inp['rows'][sl]):motion.append(dict(role=role,kind=kind,**meta,mean_pixels_per_frame=float(fl[j].norm(dim=-1).mean()),q95_pixels_per_frame=float(fl[j].norm(dim=-1).quantile(.95))))
                idx=(slice(sub[0],None,sub[2]),slice(sub[1],None,sub[2]));base={'gate':g,'proxy':p}
                for arm,phi in A.items():
                    if role=='fit':
                        if arm not in grams:
                            grams[arm]=torch.zeros(2,20,18,18,device='cuda',dtype=torch.double);targets[arm]=torch.zeros(2,20,18,2,device='cuda',dtype=torch.double)
                        for c in range(2):
                            a=phi*s[:,c,0,idx[0],idx[1]].flatten(1)[:,None,:,None];weighted=a*ww;z=torch.stack([y[:,c]-ref[:,c] for ref in base.values()],-1)[:,:,idx[0],idx[1]].flatten(2,3).double()
                            grams[arm][c]+=torch.einsum('ntpk,ntpj->tkj',a,weighted);targets[arm][c]+=torch.einsum('ntpk,ntpj->tkj',weighted,z)
                    else:
                        inc=torch.einsum('ntpk,ctkj->nctpj',phi,coef[arm]).float().reshape(*x.shape,2)*s[...,None]
                        for j,(name,ref) in enumerate(base.items()):
                            err=y-ref;per=[t.mean((1,3,4)).cpu().numpy() for t in (err.square(),(err-inc[...,j]).square(),inc[...,j].square(),err*inc[...,j])]
                            for r0,meta in enumerate(inp['rows'][sl]):
                                rows.extend(dict(kind=kind,arm=arm,reference=name,**meta,lead=t+1,base=per[0][r0,t],mse=per[1][r0,t],energy=per[2][r0,t],alignment=per[3][r0,t]) for t in range(20))
        if role=='fit':
            for a,g in grams.items():
                ridge=.003*g.diagonal(dim1=-2,dim2=-1).mean(-1).clamp_min(1e-12);coef[a]=torch.linalg.solve(g+ridge[:,:,None,None]*torch.eye(18,device='cuda'),targets[a])
    torch.save({k:v.cpu() for k,v in coef.items()},HERE/'moving_source_coeff.pt');df=pd.DataFrame(rows);df.to_csv(HERE/'moving_source_leads.csv.gz',index=False);pd.DataFrame(motion).to_csv(HERE/'observed_motion.csv.gz',index=False)
    g=df.groupby(['kind','reference','arm','file'])[['mse','base','energy','alignment']].mean().groupby(level=[0,1,2]).mean();g.to_csv(HERE/'moving_scores.csv');print((g.mse.unstack()*1e6).round(3),flush=True)
    t=g.mse.loc[(slice(None),'gate',slice(None))].unstack();drop=np.minimum(1-t.advected/t.raw,1-t.advected/t.static);go=sum(drop>.01)>=2 or drop.loc['nominal']>=.02
    (HERE/'moving_decision.json').write_text(json.dumps(dict(proceed=bool(go),gains=drop.to_dict()),indent=2)+'\n')
if __name__=='__main__':main()
