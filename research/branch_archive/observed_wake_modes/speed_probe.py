"""Separate knowledge of the transport speed from knowledge of the transported field."""
import numpy as np
import pandas as pd
import torch
from torch import nn
from train import probability
from driven import motion_context, SPEEDS
from fit_state import device
from prepare import CACHE, ROLES
from modes import ROOT, Readout, physical
from transport import candidates
from renewal import orthogonal

def assemble(role):
    d=torch.load(CACHE/(role+'.pt'))
    ix=[i for i,r in enumerate(d['rows']) if role!='fit' or r['origin']==0]
    keys=[d['rows'][i] for i in ix]
    net=Readout().cuda().eval()
    ck=torch.load(ROOT/'pixel_full_42.pt')
    net.load_state_dict(ck['model'])
    context=[]
    source=[]
    with torch.no_grad():
        for start in range(0,len(ix),8):
            px=d['pixel_features'][ix[start:start+8]].cuda()
            context.append(motion_context(px))
            source.append(physical(net(px/ck['scale']),None))
        source=torch.cat(source)
        target=(d['truth'][ix]-d['direct'][ix]).cuda()
        credit=[]
        for t in range(11,20):
            error=target[:,:,t].flatten(1)
            carrier=source[:,:,t-7:t-3].transpose(1,2)
            ages=torch.arange(7,3,-1,device='cuda')
            rows=[]
            for speed in SPEEDS:
                q=orthogonal(candidates(carrier,ages,speed))
                code=q.double()@error.double()[:,:,None]
                rows.append(code.square().sum((1,2)).float()/error.size(-1))
            credit.append(torch.stack(rows,-1))
    oracle=pd.read_csv(ROOT/f'transport_{role}.csv.gz').query("source=='true_error' and lag==4")
    index=pd.MultiIndex.from_tuples([(r['file'],r['origin'],lead) for r in keys for lead in range(12,21)],
                                    names=['file','origin','lead'])
    rewards=oracle.pivot(index=['file','origin','lead'],columns='speed',values='saved').loc[index,list(SPEEDS)]
    rewards=torch.as_tensor(rewards.to_numpy().reshape(len(keys),9,-1),device='cuda',dtype=torch.float32)
    err=target[:,:,11:20].square().mean((1,3,4))
    return keys,torch.cat(context),rewards,torch.stack(credit,1),err

def main():
    device()
    torch.manual_seed(42)
    data={role:assemble(role) for role in ROLES}
    fit_keys,context,rewards,_,_=data['fit']
    def conditions(keys):
        return torch.tensor([[r['re'],float(r['file'].split('_')[1].split('.')[0])] for r in keys],
                            device='cuda',dtype=torch.float32)
    fit_conditions=conditions(fit_keys)
    mu=context.mean(0)
    sd=context.std(0,unbiased=False).clamp_min(.02)
    # Uniform file weights: one training origin per trajectory. Discrete action
    # chosen once per window. Supervision uses only training reference fields.
    p=torch.tensor(probability(data['source_selection'][0]),device='cuda',dtype=torch.float32)
    constant=int(rewards.mean((0,1)).argmax())
    model=nn.Sequential(nn.Linear(context.size(1),12),nn.Tanh(),nn.Linear(12,len(SPEEDS))).cuda()
    nn.init.zeros_(model[-1].weight)
    nn.init.zeros_(model[-1].bias)
    with torch.no_grad():
        model[-1].bias[constant]=.1
    opt=torch.optim.AdamW(model.parameters(),lr=.008)
    best=-1
    logs=[]
    for step in range(401):
        if step%20==0:
            _,x,gain,_,_=data['source_selection']
            with torch.no_grad():
                idx=model((x-mu)/sd).argmax(-1)
                score=(gain.mean(1).gather(1,idx[:,None]).flatten()@p).item()
                logs.append(dict(step=step,saved=score))
                if score>best:
                    best=score
                    saved={k:v.detach().clone() for k,v in model.state_dict().items()}
        if step<400:
            opt.zero_grad(set_to_none=True)
            weights=model((context-mu)/sd).softmax(-1)
            loss=-(rewards.mean(1)*weights).sum(1).mean()/.0004
            loss.backward()
            opt.step()
    model.load_state_dict(saved)
    out=[]
    with torch.no_grad():
        for role,(keys,x,true,proxy,mse) in data.items():
            distances=torch.cdist(conditions(keys)/fit_conditions.std(0),fit_conditions/fit_conditions.std(0))
            if role=='fit':
                distances.fill_diagonal_(float('inf'))
            neighbors=distances.topk(4,largest=False).indices
            lookup=dict(zero=torch.full((len(keys),),SPEEDS.index(0.),device='cuda'),
                        train_constant=torch.full((len(keys),),constant,device='cuda'),
                        condition_neighbors=rewards.mean(1)[neighbors].mean(1).argmax(1),
                        observed_correlation=x[:,:8].argmax(-1),native_correlation=x[:,8:16].argmax(-1),
                        neural=model((x-mu)/sd).argmax(-1),oracle_speed_true=true.mean(1).argmax(-1),
                        oracle_speed_proxy=proxy.mean(1).argmax(-1))
            for name,idx in lookup.items():
                index=idx[:,None,None].expand(-1,9,1)
                values=torch.stack((true.gather(2,index).squeeze(2),proxy.gather(2,index).squeeze(2),mse),-1).cpu().numpy()
                for r,id_,seq in zip(keys,idx.cpu().tolist(),values):
                    out.extend(dict(split=role,**r,lead=t+12,rule=name,speed=SPEEDS[id_],
                                    true_saved=a,proxy_saved=b,mse=c) for t,(a,b,c) in enumerate(seq))
    pd.DataFrame(out).to_csv(ROOT/'speed_probe.csv.gz',index=False)
    pd.DataFrame(logs).to_csv(ROOT/'speed_validation.csv',index=False)
    torch.save(dict(model=saved,mu=mu,sd=sd),ROOT/'speed_probe.pt')

if __name__=='__main__':
    main()
