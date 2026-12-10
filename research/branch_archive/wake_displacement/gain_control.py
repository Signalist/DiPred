"""A matched restricted-input amplitude model for the 200-frame finding."""
import torch
import numpy as np
import pandas as pd
from fit_state import probability
from state_data import Native,acquire,unpack
from geometry import ROOT,ROLES,UNIT,baselines,panel,correction
from signals import Head,summarize,design
from rollout200 import inputs

def run():
    base=baselines()
    tr,va=(panel(r,base) for r in ('fit','source_selection'))
    for p in (tr,va):
        p['x']=design(summarize(p.pop('f')),'controls')
    sd,mu=torch.std_mean(tr['x'],(0,1,2,3),unbiased=False)
    scale=sd.clamp_min(.01)
    for p in (tr,va):p['x']=(p['x']-mu)/scale
    folder=ROOT/'gain_control'
    folder.mkdir(exist_ok=True)
    torch.save(dict(mu=mu,scale=scale),folder/'stats.pt')
    logs=[]
    for seed in (42,7,109):
        torch.manual_seed(seed)
        m=Head(tr['x'].shape[-1]).cuda()
        opt=torch.optim.AdamW(m.parameters(),lr=.00075)
        order=np.random.default_rng(seed).choice(len(tr['rows']),(1200,12),p=probability(tr['rows']))
        best=float('inf')
        for step in range(1201):
            if step%100==0:
                with torch.no_grad():
                    pred=va['direct']+correction(va['field'],m(va['x']),'gain')
                    score=(pred-va['y']).square().mean((1,2,3,4)).cpu().numpy()@probability(va['rows'])
                    logs.append(dict(seed=seed,step=step,mse=score))
                    if score<best:
                        best=score
                        torch.save(dict(model=m.state_dict(),step=step),folder/f'gain_{seed}.pt')
            if step==1200:break
            i=order[step]
            d=correction(tr['field'][i],m(tr['x'][i]),'gain')
            loss=((tr['direct'][i]+d-tr['y'][i])/UNIT).square().mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(),2)
            opt.step()
        print(seed,best,flush=True)
    pd.DataFrame(logs).to_csv(folder/'validation.csv',index=False)
    del tr,va
    compare(base,folder)

@torch.no_grad()
def compare(base,folder):
    native=Native()
    rows=[]
    for role in ROLES[1:]:
        cases,batch=inputs(role)
        for mode in ('controls','full'):
            weights=folder if mode=='controls' else ROOT/'method'
            stats=torch.load(weights/'stats.pt')
            for seed in (42,7,109):
                m=Head(len(stats['mu'])).cuda()
                m.load_state_dict(torch.load(weights/f'gain_{seed}.pt')['model'])
                for i in range(0,len(cases),4):
                    sample=batch[i:i+4].cuda()
                    history=sample[:,:,:20].contiguous()
                    for j in range(10):
                        b,f,_,calls=acquire(native,history)
                        assert calls==4*len(b)
                        f=(f-base[0]['mean'])/base[0]['scale']
                        v=b+UNIT*unpack(base[1](f)[0])
                        coeff=m((design(summarize(f),mode)-stats['mu'])/stats['scale'])
                        w=b-history.mean(2,keepdim=True)
                        d=correction(w,coeff,'gain')
                        history=v+d
                        y=sample[:,:,20+20*j:40+20*j]
                        error=(history-y).square().mean((1,3,4))
                        ratio=(w+d).square().mean((1,3,4))/w.square().mean((1,3,4)).clamp_min(1e-20)
                        al=(2*d*(y-v)).mean((1,3,4))
                        en=d.square().mean((1,3,4))
                        vals=torch.stack((error,ratio,al,en),-1).cpu().numpy()
                        for case,arr in zip(cases[i:i+4],vals):
                            rows.extend((role,case['file'],case['origin'],seed,mode,j+1,t+1,*r)
                                        for t,r in enumerate(arr))
                print(role,mode,seed,flush=True)
    pd.DataFrame(rows,columns=['split','file','origin','seed','mode','window','lead_in_window',
        'mse','relative_wave_energy','alignment','energy']).to_csv(folder/'leads.csv.gz',index=False)
if __name__=='__main__':run()
