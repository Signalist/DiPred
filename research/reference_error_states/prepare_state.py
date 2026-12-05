import json
import numpy as np
import pandas as pd
import torch
from fit_state import device,load_split,probability
from records import records
from wave_model import restore
from common import ROOT,CACHE,ROLES,legal,states,first_positive,file_hash,UNIT

@torch.inference_mode()
def main():
    device()
    CACHE.mkdir(exist_ok=True,parents=True)
    models={a:restore('prefix',a,42) for a in ('fixed','local')}
    manifest={}
    pairs,energy=[],[]
    for role in ROLES:
        raw=load_split(role)
        parent=records(role)
        rows=raw['rows']
        assert rows==parent['rows'] and torch.equal(raw['y'],parent['truth']) and torch.equal(raw['b'],parent['native'])
        x,b,v,y=[obj.cuda() for obj in (raw['x'],raw['b'],parent['direct'],raw['y'])]
        e=y-v
        pr=torch.tensor(probability(rows),dtype=torch.float32,device='cuda')
        if role=='fit':
            tau=(pr@e.square().mean((2,3,4))).sqrt()[None,:,None,None,None]
            (ROOT/'scale.json').write_text(json.dumps(dict(threshold=tau.flatten().tolist()),indent=2)+'\n')
        cls=states(e,tau)
        if role=='fit':
            prior=torch.stack([(pr[:,None,None]*(cls==k).float().mean((-1,-2))).sum(0) for k in range(3)],2)
            mean=torch.stack([(pr[:,None,None]*((cls==k)*e).mean((-1,-2))).sum(0) for k in range(3)],2)/prior.clamp_min(1e-9)
            clocks=first_positive(cls)
            clock=torch.stack([(pr[:,None]*(clocks==k).float().mean((-1,-2))).sum(0) for k in range(21)],1)
            torch.save(dict(prior=prior.cpu(),mean=mean.cpu(),clock=clock.cpu()),ROOT/'train_priors.pt')
            alphas={}
        obs=legal(x,b,v)
        pack=dict(rows=rows,z=obs.cpu(),e=e.cpu(),base=v.cpu())
        for arm,net in models.items():
            w=torch.cat([net(block[:,:,-8:]) for block in x.split(10)])
            delta=w-v[:,:,:12]
            a=(2*delta*e[:,:,:12]).mean((1,3,4))
            power=delta.square().mean((1,3,4))
            base=e[:,:,:12].square().mean((1,3,4))
            if role=='fit':
                alphas[arm]=(pr@a)/(2*(pr@power))
            alpha=alphas[arm]
            observed=(w-y[:,:,:12]).square().mean((1,3,4))
            np.testing.assert_allclose((base-a+power).cpu(),observed.cpu(),atol=1e-8)
            arr=torch.stack([base,observed,a,power,a-power,base-alpha*a+alpha.square()*power],-1).cpu().numpy()
            for r,seq in zip(rows,arr):
                pairs.extend(dict(split=role,**r,arm=arm,lead=t+1,mse_v=m,mse_w=wm,alignment=h,power=p,net=n,calibrated_mse=cm) for t,(m,wm,h,p,n,cm) in enumerate(seq))
            pack[arm]=delta.flatten(1,2).cpu()/UNIT
        if role=='fit':
            (ROOT/'calibration.json').write_text(json.dumps({k:v.tolist() for k,v in alphas.items()},indent=2)+'\n')
        for k in range(3):
            frac=(cls==k).float().mean((1,3,4))
            en=((cls==k)*e.square()).mean((1,3,4))
            arr=torch.stack((frac,en),-1).cpu().numpy()
            for r,seq in zip(rows,arr):
                energy.extend(dict(split=role,**r,state=k,lead=t+1,fraction=f,energy=s) for t,(f,s) in enumerate(seq))
        path=CACHE/(role+'.pt')
        torch.save(pack,path)
        manifest[role]=dict(cache=file_hash(path),rows=rows)
        print(role,len(rows),flush=True)
        del raw,parent,pack,x,b,v,y,obs,e,cls
    (ROOT/'inputs.json').write_text(json.dumps(manifest,indent=2)+'\n')
    pd.DataFrame(pairs).to_csv(ROOT/'complement.csv.gz',index=False)
    pd.DataFrame(energy).to_csv(ROOT/'state_energy.csv.gz',index=False)
if __name__=='__main__':
    main()
