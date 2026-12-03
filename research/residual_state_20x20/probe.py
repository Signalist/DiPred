"""Offline diagnosis only. No learned coefficient here enters forecast.py."""
import numpy as np
import pandas as pd
import torch

from state_data import HERE, OUT, UNIT, pack
from fit_state import device, load_split, normalize, restored, probability

@torch.inference_mode()
def blocks(role,base,model,stats):
    data=load_split(role)
    probs=probability(data['rows'])
    for i in range(0,len(probs),8):
        sl=slice(i,i+8)
        x=normalize({'f':data['f'][sl]},stats)
        native,truth=data['b'][sl].cuda(),data['y'][sl].cuda()
        direct,_,g=base(x)
        target=pack((truth-native)/UNIT)-direct
        d,state,f=model(x)
        lead=torch.linspace(0,1,20,device=x.device)[None,:,None,None,None].expand_as(f[...,:1])
        p=x[...,:32].square().mean(-1,keepdim=True).sqrt()
        b=pack(native).square().mean(-1,keepdim=True).sqrt()
        norm=direct.square().mean(-1,keepdim=True).sqrt()
        ctl=torch.cat((torch.ones_like(p),lead,lead.square(),p,b,norm),-1)
        def design(*extra):
            return torch.cat((ctl,*extra),-1)[:,1:].contiguous()
        prev=target[:,:-1]
        first=target[:,:1].expand_as(prev)
        predicted=d[:,:-1]
        current=design(f)
        def appended(v):
            return torch.cat((current,v),-1)
        fields=dict(control=design(),current=current,state=design(state),current_direct=design(f,g),
                    current_state=design(f,state),true_previous=appended(prev),true_first=appended(first),
                    predicted_previous=appended(predicted))
        yield data['rows'][sl],probs[sl],fields,target[:,1:],target,d

def fit(gram,cross):
    scale=torch.diagonal(gram).clamp_min(1.e-12).sqrt()
    G=gram/(scale[:,None]*scale[None])
    penalty=.001*torch.eye(len(scale),dtype=G.dtype,device=G.device)
    penalty[0,0]=0.
    return (torch.linalg.solve(G+penalty,cross/scale[:,None])/scale[:,None]).float()

@torch.inference_mode()
def main():
    import argparse
    p=argparse.ArgumentParser()
    p.add_argument('--arm',default='k4')
    p.add_argument('--seed',type=int,default=42)
    p.add_argument('--reuse-fit',action='store_true')
    args=p.parse_args()
    arm=args.arm
    device()
    stats=torch.load(HERE/'weights/normalization.pt',map_location='cuda')
    base=restored('direct_long',42)
    model=restored(arm,args.seed)
    suffix=arm if args.seed==42 else f'{arm}_{args.seed}'
    if args.reuse_fit:
        fitted=torch.load(OUT/f'offline_probe_{suffix}.pt',map_location='cuda')
        coefficients,basis=fitted['weights'],fitted['basis']
    else:
        grams,crosses={},{}
        cov=torch.zeros(32,32,device='cuda',dtype=torch.float64)
        for rows,prob,fields,y,target,_ in blocks('fit',base,model,stats):
            weights=torch.as_tensor(prob,dtype=torch.float64,device=y.device)[:,None,None,None,None]
            T=target.flatten(0,3).double()
            cov+=T.T @ (target.double()*weights/np.prod(target.shape[1:4])).flatten(0,3)
            for name,a in fields.items():
                t=a.flatten(0,3).double()
                weighted=(a.double()*weights/np.prod(a.shape[1:4])).flatten(0,3)
                grams[name]=grams.get(name,0)+weighted.T@t
                crosses[name]=crosses.get(name,0)+weighted.T@y.flatten(0,3).double()
        coefficients={k:fit(g,crosses[k]) for k,g in grams.items()}
        basis=torch.linalg.eigh(cov)[1][:,-16:].float()
        torch.save(dict(weights=coefficients,basis=basis),OUT/f'offline_probe_{suffix}.pt')
    scores,geometry=[],[]
    for role in ('fit','source_selection','development','historical'):
        for rows,_,fields,y,target,d in blocks(role,base,model,stats):
            forecasts={k:fields[k]@w for k,w in coefficients.items()}
            forecasts.update(zero=torch.zeros_like(y),oracle_head_on_estimate=fields['predicted_previous']@coefficients['true_previous'])
            for name,pred in forecasts.items():
                leads=(pred-y).square().mean((2,3,4)).cpu().numpy()*UNIT**2
                for row,v in zip(rows,leads):
                    scores.append(dict(split=role,readout=name,**row,mse=v.mean(),lead2=v[0],late=v[-5:].mean()))
            for label,sl in [('first',slice(0,1)),('later',slice(1,20))]:
                u,v=target[:,sl]@basis,d[:,sl]@basis
                dims=(1,2,3,4)
                vals=torch.stack((u.mean(dims),v.mean(dims),u.std(dims),v.std(dims),
                    (u*v).mean(dims)/(u.square().mean(dims)*v.square().mean(dims)).sqrt().clamp_min(1.e-20),
                    ((target[:,sl]-(u@basis.T))**2).mean(dims)),1).cpu().numpy()
                for row,value in zip(rows,vals):
                    geometry.append(dict(split=role,segment=label,**row,**dict(zip(['truth_mean','estimated_mean','truth_sd','estimated_sd','cosine','truth_rank16_reconstruction_mse_scaled'],value))))
    pd.DataFrame(scores).to_csv(OUT/f'probe_{suffix}.csv.gz',index=False)
    pd.DataFrame(geometry).to_csv(OUT/f'latent_distribution_{suffix}.csv.gz',index=False)

if __name__=='__main__':
    main()

