import argparse
import copy
import numpy as np
import pandas as pd
import torch
from evaluate import metrics
from fit_state import probability,device
from state_data import UNIT
from modes import ROOT,Readout,physical
from prepare import CACHE,ROLES
from driven import Driven,motion_context


@torch.no_grad()
def load(role,seed):
    data=torch.load(CACHE/(role+'.pt'))
    head=Readout().cuda().eval()
    ck=torch.load(ROOT/f'pixel_full_{seed}.pt')
    head.load_state_dict(ck['model'])
    source=[]
    context=[]
    for px in data['pixel_features'].split(8):
        px=px.cuda()
        source.append(physical(head(px/ck['scale']),None))
        context.append(motion_context(px))
    return dict(rows=data['rows'],source=torch.cat(source),context=torch.cat(context),
                direct=data['direct'].cuda(),truth=data['truth'].cuda())


def fit(tr,va,arm,seed):
    torch.manual_seed(seed)
    model=Driven().cuda()
    if arm=='transport':
        # Fit-origin diagnostic selected +1 grid cell per frame for lag four.
        # The zero initial gate preserves predictions, and speed can move both ways.
        model.net[-1].bias.data[1]=np.arctanh(1/3)
    opt=torch.optim.AdamW(model.parameters(),lr=.001)
    mu=tr['context'].mean(0)
    sd=tr['context'].std(0,unbiased=False).clamp_min(.02)
    w=torch.tensor(probability(va['rows']),dtype=torch.float32,device='cuda')
    order=np.random.default_rng(seed).choice(len(tr['rows']),(700,12),p=probability(tr['rows']))
    def delta(data,ids):
        return model(data['source'][ids],(data['context'][ids]-mu)/sd,arm)
    log=[]
    best=float('inf')
    for step in range(701):
        if step%25==0:
            with torch.no_grad():
                val=va['direct']+delta(va,slice(None))-va['truth']
                mse=(val.square().mean((1,2,3,4))@w).item()
                log.append(dict(step=step,mse=mse))
                if mse<best:
                    best=mse
                    ck=dict(model=copy.deepcopy(model.state_dict()),step=step,mu=mu,sd=sd,arm=arm)
        if step==700:
            break
        idx=order[step]
        opt.zero_grad(set_to_none=True)
        loss=((tr['direct'][idx]+delta(tr,idx)-tr['truth'][idx])/UNIT).square().mean()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),2)
        opt.step()
    torch.save(ck,ROOT/f'driven_{arm}_{seed}.pt')
    pd.DataFrame(log).to_csv(ROOT/f'driven_{arm}_{seed}_validation.csv',index=False)
    print(arm,seed,ck['step'],best,flush=True)
    return ck


@torch.inference_mode()
def score(panels,seed,arm,ck):
    net=Driven().cuda().eval()
    net.load_state_dict(ck['model'])
    all_frames=[]
    all_windows=[]
    for role,p in panels.items():
        if role=='fit':
            continue
        context=(p['context']-ck['mu'])/ck['sd']
        for intervention in ([None,'stop','flip'] if arm=='transport' else [None]):
            name='driven_'+arm+(('_'+intervention) if intervention else '')
            d=net(p['source'],context,arm,intervention)
            base,y=p['direct'],p['truth']
            pred=base+d
            m,leads=metrics(pred,y,base)
            a=(2*(y-base)*d).mean((1,3,4))
            energy=d.square().mean((1,3,4))
            m.update(alignment=a.mean(1),spatial_x_mse=(pred.diff(dim=-1)-y.diff(dim=-1)).square().mean((1,2,3,4)))
            vals=torch.stack(list(m.values()),1).cpu().numpy()
            seq=torch.stack((leads,a,energy),2).cpu().numpy()
            for row,v,frames in zip(p['rows'],vals,seq):
                keys=dict(split=role,**row,seed=seed,arm=name)
                all_windows.append(dict(**keys,**dict(zip(m,v))))
                all_frames.extend(dict(**keys,lead=t+1,mse=mse,alignment=al,energy=en)
                                  for t,(mse,al,en) in enumerate(frames))
    slug=f'driven_{arm}_{seed}'
    pd.DataFrame(all_windows).to_csv(ROOT/(slug+'_windows.csv.gz'),index=False)
    pd.DataFrame(all_frames).to_csv(ROOT/(slug+'_frames.csv.gz'),index=False)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--seeds',nargs='+',type=int,default=[42,7,109])
    args=parser.parse_args()
    device()
    for seed in args.seeds:
        panels={r:load(r,seed) for r in ROLES}
        for arm in ('transport','mix'):
            score(panels,seed,arm,fit(panels['fit'],panels['source_selection'],arm,seed))
