"""All twenty measured physical lead errors on source; previous FD/profile calls are separate."""
import numpy as np,pandas as pd,torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sv_paths import HERE,source
from features import MatchedAffineIssue,output
from fit import load,apply
from fit_tangent import design_j,use
from tangent import tangent
from flow import Native
from fit_state import device
from dataset_v5 import iterdata

def main():
    device();n=Native();m=MatchedAffineIssue(2400,42);mods=torch.load(HERE/'readouts.pt');jmods=torch.load(HERE/'tangent_readouts.pt');arr=[]
    for role in ('source_selection','sim_validation'):
        d=source(role);obs=load(role);assert list(d['rows'])==list(obs['rows'])
        natives=[];met=[]
        for raw,rr in iterdata(role):natives.append(raw['b']);met+=rr
        assert met==d['rows'];native=torch.cat(natives)
        for i in range(0,len(met),6):
            sl=slice(i,i+6);x=d['x'][sl].cuda();bk=d['bank'][sl].cuda();y=d['y'][sl].cuda();base=m.from_fields(x,bk);vv={k:obs[k][sl].cuda() for k in ('scale','known')};p=obs['physics'][sl].cuda();s=obs['sensitivity'][sl].cuda();fields={'native':native[sl].cuda(),'affine':base,'B':bk[:,:,3],'T':bk[:,:,2]}
            for name in ('physical','extra_physical','native','shift','absolute'):
                a,k,u=apply(mods[name],p,s,vv);fields['vjp' if name=='native' else name]=output(a,k,base,bk)
            _,j=tangent(n,x)
            for name,m0 in jmods.items():
                raw,_,cols=design_j(j,base,bk,name,vv['scale']);a,k,c,_=use(m0,torch.cat([p,cols],-1),vv);fields[name]=output(a,k,base,bk)+c.repeat_interleave(5,2).repeat_interleave(8,3).repeat_interleave(8,4)*raw
            for arm,val in fields.items():
                z=(val-y).square().mean((1,3,4)).cpu().tolist()
                for r,seq in zip(met[sl],z):
                    arr.extend(dict(**r,role=role,arm=arm,lead=k+1,mse=w) for k,w in enumerate(seq))
    d=pd.DataFrame(arr);d.to_csv(HERE/'lead_windows.csv.gz',index=False)
    d=d.groupby(['role','domain','arm','file','lead']).mse.mean().groupby(level=[0,1,2,4]).mean().reset_index()
    ref=d[d.arm=='native'][['role','domain','lead','mse']].rename(columns={'mse':'native'})
    d=d.merge(ref,on=['role','domain','lead'],validate='many_to_one');d['reduction']=100*(1-d.mse/d.native);d.to_csv(HERE/'lead_domains.csv',index=False)
    for domain,g in d.groupby('domain'):
        for k,unit,axis in [('mse',1e6,'Physical MSE (×10⁻⁶)'),('reduction',1,'MSE reduction from Native (%)')]:
            fig,ax=plt.subplots(figsize=(10,4))
            for tag,lab in [('native','Native'),('affine','Affine stack'),('B','Band corrector B'),('T','History T'),('physical','Physical readout'),('vjp','VJP'),('jvp_basis','Output JVP')]:
                t=g[g.arm==tag].sort_values('lead');assert len(t)==20;ax.plot(t.lead,t[k]*unit,label=lab)
            ax.set(xlabel='Physical frame lead',ylabel=axis,title=domain.replace('_',' '));ax.grid(alpha=.2);ax.legend(ncol=4,fontsize=8);fig.tight_layout();fig.savefig(HERE/(domain+'_'+k+'.png'),dpi=120);plt.close(fig)
if __name__=='__main__':main()
