"""Test signed response in forecast coordinates as a third independently fitted field direction."""
import os,json,time
from pathlib import Path
import torch,pandas as pd,numpy as np
from fit import load,flat,norm,undo,apply
from build import selected
from features import tiles,MatchedAffineIssue
from tangent import tangent
from flow import Native
from sv_paths import HERE,ALLOWED,source,weights,sha
from fit_state import device
from sensitivity_summary import compare

JARMS=('physical_basis','jvp_basis','shift_basis')
def maps(j,base,bank,arm):
    if arm=='physical_basis':raw=base-bank[:,:,5]
    elif arm=='shift_basis':raw=j.flip(2).roll((6,11),(-2,-1))
    else:raw=j
    z=tiles(raw);gap=tiles(bank[:,:,3]-bank[:,:,2]);p=tiles(base)
    versions=[tiles(bank[:,:,a])-p for a in range(7)]
    dynamic=z.reshape(*z.shape[:-1],5,64);dynamic=(dynamic-dynamic.mean(-2,keepdim=True)).flatten(-2)
    return raw,z,gap,p,versions,dynamic
def design_j(j,base,bank,arm,sc):
    raw,z,g,p,vs,dyn=maps(j,base,bank,arm);means=[]
    for a in (z,dyn):
        r=[a.mean(-1)/sc,a.square().mean(-1).clamp_min(1e-18).sqrt()/sc]
        r.extend([(a*b).mean(-1)/sc.square() for b in (g,*vs)])
        means.append(torch.stack(r,-1).asinh())
    v=torch.cat(means,-1);return raw,z,torch.cat((v,v.flip(1)),-1)
def make(role,model,native):
    d=source(role);obs=load(role);ix=selected(role,d['rows']);assert [d['rows'][k] for k in ix]==obs['rows']
    blocks={};times=[]
    for i in range(0,len(ix),6):
        ids=ix[i:i+6];sl=slice(i,i+6);x=d['x'][ids].cuda();bank=d['bank'][ids].cuda()
        torch.cuda.synchronize();st=time.perf_counter();_,j=tangent(native,x);torch.cuda.synchronize();times.append(dict(role=role,n=len(x),ms=1000*(time.perf_counter()-st)))
        base=model.from_fields(x,bank);y=d['y'][ids].cuda();gap=tiles(bank[:,:,3]-bank[:,:,2]);e=tiles(y-base);sc=obs['scale'][sl].cuda()
        for arm in JARMS:
            _,z,cols=design_j(j,base,bank,arm,sc)
            for key,v in dict(J=z.mean(-1),J2=z.square().mean(-1),JD=(z*gap).mean(-1),JE=(z*e).mean(-1),cols=cols).items():
                blocks.setdefault((arm,key),[]).append(v.cpu())
    for k,v in blocks.items():obs[k]=torch.cat(v)
    pd.DataFrame(times).to_csv(HERE/(role+'_tangent_cost.csv'),index=False)
    return obs
def join(ds,key):return torch.cat([flat(ds[r][key][...,None]).cuda().double() for r in ALLOWED[:2]],1)
def get_x(d,arm):return flat(torch.cat((d['physics'],d[arm,'cols']),-1))
def fit(ds,arm):
    p=torch.cat([get_x(ds[r],arm).cuda().double() for r in ALLOWED[:2]],1)
    w=torch.cat([torch.tensor(.5*weights(ds[r]['rows']),device='cuda').repeat_interleave(32)/32 for r in ALLOWED[:2]])[None,:,None]
    mu=(p*w).sum(1,keepdim=True);sd=((p-mu).square()*w).sum(1,keepdim=True).clamp_min(.0009).sqrt();p=norm(p,mu,sd);sz=p.size(-1)
    sc,d,d2,e,de=[join(ds,k) for k in ('scale','D','D2','E','DE')];j,j2,jd,je=[join(ds,(arm,k)) for k in ('J','J2','JD','JE')]
    gram=lambda a:p.transpose(1,2)@(p*w*a);rhs=lambda a:p.transpose(1,2)@(w*a)
    blocks=[[sc.square(),sc*d,sc*j],[sc*d,d2,jd],[sc*j,jd,j2]]
    g=torch.cat([torch.cat([gram(z) for z in grp],2) for grp in blocks],1)
    def solve(g,r):return torch.linalg.solve(g+.03*torch.diag_embed(g.diagonal(dim1=1,dim2=2).clamp_min(1e-14))+torch.eye(g.size(-1),device=g.device)*1e-14,r).squeeze(2).float().cpu()
    return dict(arm=arm,mu=mu.float().cpu(),sd=sd.float().cpu(),beta=solve(g,torch.cat((rhs(sc*e),rhs(de),rhs(je)),1)),utility=solve(gram(sc.pow(4)),rhs(2*de*sc.square())),columns=sz)
def use(model,x,obs):
    n=len(x);phi=norm(flat(x),model['mu'].to(x.device),model['sd'].to(x.device));width=model['columns']
    par=lambda v:undo(torch.einsum('inl,il->in',phi,v.to(x.device)),n)
    a,k,h=[par(z) for z in model['beta'].split(width,1)];return a*obs['scale'],k,h,obs['known']+obs['scale'].square()*par(model['utility'])
def main():
    device();native=Native();model=MatchedAffineIssue(2400,42);ds={r:make(r,model,native) for r in ALLOWED};weights_out={};records=[]
    for arm in JARMS:
        m=fit(ds,arm);weights_out[arm]=m
        for role in ALLOWED[2:]:
            z=ds[role];a,k,h,pr=use(m,torch.cat([z['physics'],z[arm,'cols']],-1),z);g=z['D'];j=z[arm,'J']
            mse=z['E2']+a.square()+k.square()*z['D2']+h.square()*z[arm,'J2']+2*(a*k*g+a*h*j+k*h*z[arm,'JD'])-2*(a*z['E']+k*z['DE']+h*z[arm,'JE'])
            truth=z['known']+2*z['DE'];pooled=lambda t:t.mean((1,3,4))
            for i,r in enumerate(z['rows']):
                for label,sl in [('full',slice(None)),('first5',slice(0,1)),('last5',slice(3,4))]:
                    u=pooled(pr)[i,sl].mean().item();t=pooled(truth)[i,sl].mean().item();records.append(dict(**r,role=role,arm=arm,segment=label,mse=pooled(mse)[i,sl].mean().item(),utility_error=(u-t)**2,tile_utility_mse=pooled((pr-truth).square())[i,sl].mean().item(),utility_pred=u,utility_truth=t))
        print('complete',arm,flush=True)
    torch.save(weights_out,HERE/'tangent_readouts.pt')
    d=pd.DataFrame(records);d.to_csv(HERE/'tangent_windows.csv.gz',index=False);ids=['role','domain','file'];comps=[]
    files=d.groupby(['arm','segment',*ids])[['mse','utility_error','tile_utility_mse']].mean().reset_index();files.to_csv(HERE/'tangent_files.csv',index=False)
    for seg,ff in files.groupby('segment'):
        a=ff[ff.arm=='jvp_basis'].set_index(ids)
        for ref,b in ff.groupby('arm'):
            if ref=='jvp_basis':continue
            for met in ('mse','utility_error','tile_utility_mse'):
                z=pd.concat([a[met].rename('candidate'),b.set_index(ids)[met].rename('ref')],axis=1).reset_index()
                for pop in ('equal_sides','source_selection','sim_validation'):comps.append(dict(segment=seg,control=ref,metric=met,population=pop,**compare(z,pop)))
    pd.DataFrame(comps).to_csv(HERE/'tangent_pairs.csv',index=False)
if __name__=='__main__':main()
