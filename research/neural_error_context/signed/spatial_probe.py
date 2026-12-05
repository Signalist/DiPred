"""Fraction of residual predictability attributable to the irrotational signed support subspace."""
import numpy as np,pandas as pd,json
from paths import HERE
from operator_net import torch,scale
from coherent import CoherentOperator
from issue_signed import load_net
from data_src import prepare
from fit_state import device,probability

def project(field,arm):
    # [B,T,K,C,H,W], vector components (horizontal, vertical). The complex
    # differences make +Nyquist compatible with real-valued output on even grids.
    if arm=='uv':
        p=field.clone();p[:,:,:,1]=0;return p
    if arm=='unsplit':return field
    h,w=field.shape[-2:];z=torch.fft.rfft2(field);ky=torch.fft.fftfreq(h,device=z.device)[:,None];kx=torch.fft.rfftfreq(w,device=z.device)[None]
    gx=torch.exp(2j*torch.pi*kx)-1;gy=torch.exp(2j*torch.pi*ky)-1
    if arm=='aspect2':gx=gx*.5
    if arm=='band':
        freq=ky.square()+kx.square();mask=freq<=freq.median();v=z*mask
    else:
        norm=gx.abs().square()+gy.abs().square();con=(gx*z[:,:,:,0]+gy*z[:,:,:,1])/norm.clamp_min(1e-12);v=torch.stack([gx.conj()*con,gy.conj()*con],3)
    return torch.fft.irfft2(v,s=(h,w))

def directions(x,q,h,net,gate):
    m,s=scale(x);p,e,raw=net.observed(x,m,s);base=gate(x,q,h)
    simple=[q-h,p-h,(x[:,:,-1:]-h),(m-h)];seq=e.permute(0,1,3,2,4,5).flatten(1,2)*s[:,:,0][:,None];
    # Use three cut-averaged support leads; two signed vector components per field.
    seq=seq.reshape(len(x),3,3,2,*x.shape[-2:]).mean(1)
    dv=torch.stack(simple,1).permute(0,3,1,2,4,5);seq=seq[:,None].expand(-1,20,-1,-1,-1,-1)
    return base,torch.cat([dv,seq],2)
@torch.no_grad()
def main():
    device();proxy=CoherentOperator('proxy_signed').cuda().eval();gate=load_net('gate_only_42_900');coef={};gg={};vv={};result=[];checks=[];arms=['helmholtz','without_support','uv','band','unsplit','aspect2']
    for role in ['fit','source_selection']:
        inp=prepare(role);wt=torch.as_tensor(probability(inp['rows']),device='cuda',dtype=torch.double)
        for j,(kind,arr) in enumerate(inp['views'].items()):
            for i in range(0,len(wt),4):
                sl=slice(i,i+4);x,q,y,h=[a[sl].cuda() for a in arr];base,D=directions(x,q,h,proxy,gate);error=(y-base).transpose(1,2);weight=wt[sl]/((x-x.mean(2,keepdim=True)).square().flatten(1).mean(1)+4e-6)*(.5 if j==0 else .25)
                hp=project(D,'helmholtz')
                if i==0:
                    cross=(hp*(D-hp)).sum()/D.square().sum().clamp_min(1e-12);ip=(project(hp,'helmholtz')-hp).abs().max();checks.append(dict(role=role,view=kind,normalized_orthogonality=float(cross),idempotence_max=float(ip)))
                for a in arms:
                    directions_here=D[:,:,:4] if a=='without_support' else D
                    sub=hp[:,:,:4] if a=='without_support' else (hp if a=='helmholtz' else project(D,a));blocks=[sub] if a=='unsplit' else [sub,directions_here-sub];V=torch.cat(blocks,2)
                    if role=='fit':
                        # Deterministically rotate a 2x2 stratified spatial quadrature across windows.
                        iz=(i//4)%4;A=V[:,:,:,:,(iz//2)::2,(iz%2)::2].flatten(3).double();E=error[:,:,:,(iz//2)::2,(iz%2)::2].flatten(2).double();aw=A*weight[:,None,None,None]
                        if a not in gg:gg[a]=0.;vv[a]=0.
                        gg[a]+=torch.einsum('ntkp,ntjp->tkj',A,aw);vv[a]+=torch.einsum('ntkp,ntp->tk',aw,E)
                    else:
                        delta=torch.einsum('ntkchw,tk->ntchw',V,coef[a]).transpose(1,2);all_lead=[v.mean((1,3,4)).cpu().tolist() for v in ((y-base).square(),(y-base-delta).square(),delta.square(),delta*(y-base))]
                        for n,meta in enumerate(inp['rows'][sl]):result.extend(dict(**meta,kind=kind,arm=a,lead=t+1,base=all_lead[0][n][t],mse=all_lead[1][n][t],energy=all_lead[2][n][t],dot=all_lead[3][n][t]) for t in range(20))
        if role=='fit':
            for a,g in gg.items():
                lam=.003*g.diagonal(dim1=-2,dim2=-1).mean(-1).clamp_min(1e-12);coef[a]=torch.linalg.solve(g+lam[:,None,None]*torch.eye(g.size(-1),device='cuda'),vv[a].unsqueeze(-1)).squeeze(-1).float()
    pd.DataFrame(checks).to_csv(HERE/'spatial_numerics.csv',index=False);assert max(abs(c['normalized_orthogonality']) for c in checks)<1e-5
    torch.save({k:v.cpu() for k,v in coef.items()},HERE/'spatial_source_coeff.pt');tab=pd.DataFrame(result);tab.to_csv(HERE/'spatial_source_leads.csv.gz',index=False);g=tab.groupby(['kind','arm','file'])[['mse','base','energy','dot']].mean().groupby(level=[0,1]).mean();g.to_csv(HERE/'spatial_source_scores.csv');v=g.mse.unstack();base=g.base.unstack().iloc[:,0];gain=1-v.helmholtz/pd.concat([v[['uv','without_support','unsplit','band']].min(1),base],axis=1).min(1);go=sum(gain>.01)>=2 or gain.loc['nominal']>=.02
    print((v*1e6).round(3),gain,flush=True);(HERE/'spatial_gate.json').write_text(json.dumps(dict(proceed=bool(go),gains=gain.to_dict()),indent=2)+'\n')
if __name__=='__main__':main()
