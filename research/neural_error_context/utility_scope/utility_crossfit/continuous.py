"""Test whether binary endpoint decisions hid continuous, physically useful utility."""
import numpy as np
import pandas as pd
import torch
from extract import HERE,PAIRS,VAL,DEV,bundle,score,prepared,output,load_reverse,read,square,device

@torch.no_grad()
def energy():
    device();rev=load_reverse('expanded');s=read('expanded','signed',42);hist=read('expanded','history',42)
    rows=[]
    for role in VAL+DEV:
        pk=bundle(role);x,z,_=pk['data']
        for i in range(0,len(x),4):
            sl=slice(i,i+4);xx=x[sl].cuda();zz=z[sl].cuda();f,n,b=prepared(xx,zz[:,:,[0,1,2,3,3,2,1]],rev,'signed')
            h0=output(s,f,n,b);h1=output(hist,f,n,b);full,_=score(xx,zz,rev,s,hist)
            for name,diff in zip(PAIRS,(zz[:,:,5]-zz[:,:,2],zz[:,:,4]-zz[:,:,3],full-h0,full-h1)):
                ed=square(diff-diff.mean(2,True)).cpu().numpy();en=square(diff).cpu().numpy()
                rows.append(pd.DataFrame(pk['rows'][sl]).assign(role=role,pair=name,dynamic_energy=ed,full_energy=en))
    return pd.concat(rows,ignore_index=True)

def run():
    dyn=energy();keys=['role','domain','file','member','origin','rate','pair']
    out=[]
    for pair in PAIRS:
        pred=pd.read_pickle(HERE/f'{pair}_predictions.pkl.gz').query("sign==1")
        d=pred.merge(dyn[keys+['dynamic_energy','full_energy']],on=keys,validate='many_to_one');assert len(pred)==len(d)
        assert np.allclose(d.full_energy,d.en,rtol=2e-4,atol=1e-12)
        du=d.hdyn-d.ndyn;den=d.en.to_numpy()
        fit=d.score.to_numpy()*(d.en.to_numpy()+.05*d['var'].to_numpy())
        gate=np.clip(.5*(1+fit/np.maximum(den,1e-16)),0,1)
        d['continuous_weight']=gate
        d['soft_risk']=d.hmse-gate*d.u-gate*(1-gate)*d.en
        d['soft_dynamic']=d.hdyn-gate*du-gate*(1-gate)*d.dynamic_energy
        d['hard_risk']=np.where(d.score>0,d.nmse,d.hmse)
        d['hard_dynamic']=np.where(d.score>0,d.ndyn,d.hdyn)
        d['oracle_weight']=np.clip(.5*(1+d.u/np.maximum(den,1e-16)),0,1)
        a=d.oracle_weight;d['soft_oracle']=d.hmse-a*d.u-a*(1-a)*d.en
        d['half']=.5*(d.hmse+d.nmse)-.25*d.en;d['dyn_half']=.5*(d.hdyn+d.ndyn)-.25*d.dynamic_energy
        assert (d.soft_risk>=-1e-7).all()
        key=['pair','training','excluded','role','domain','readout','inputs'];col=['soft_risk','soft_dynamic','soft_oracle','hard_risk','hard_dynamic','hmse','nmse','hdyn','ndyn','half','dyn_half','continuous_weight']
        per=d.groupby(key+['file'])[col].mean().reset_index();out.append(per)
    f=pd.concat(out,ignore_index=True);f.to_csv(HERE/'continuous_files.csv.gz',index=False)
    b=f.groupby(key)[col].mean().reset_index()
    for name,r in [('native','nmse'),('history','hmse'),('binary','hard_risk'),('half','half')]: b['gain_'+name]=100*(1-b.soft_risk/b[r])
    for name,r in [('native','ndyn'),('history','hdyn'),('binary','hard_dynamic'),('half','dyn_half')]: b['dynamic_'+name]=100*(1-b.soft_dynamic/b[r])
    b.to_csv(HERE/'continuous_domains.csv.gz',index=False)
if __name__=='__main__':run()
