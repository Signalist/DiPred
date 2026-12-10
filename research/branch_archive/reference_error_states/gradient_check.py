"""Compare gradients of the recorded objectives on common real train batches."""
import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F
from fit_state import device,probability
from common import ROOT,load,states,threshold,UNIT
from train_error import restored

def main():
    device()
    raw=load('fit')
    tau=threshold()
    order=np.random.default_rng(281).choice(len(raw['rows']),(24,8),p=probability(raw['rows']))
    rows=[]
    for arm in ('mt','mix_ce','mix_cond'):
        for seed in (42,7,109):
            net=restored(arm,seed)
            params=tuple(net.encoder.parameters())
            for j,ix in enumerate(order):
                z,e=[raw[k][ix].cuda() for k in ('z','e')]
                k=states(e,tau)
                out,logits,am=net(z,tau)
                mse=((out-e)/UNIT).square().mean()
                losses={'state_ce':.1*F.cross_entropy(logits.movedim(3,1),k)}
                if arm=='mix_cond':
                    losses['conditional_amplitude']=.25*((am.gather(3,k.unsqueeze(3)).squeeze(3)-e)/UNIT).square().mean()
                def gradient(loss):
                    return torch.cat([g.flatten() for g in torch.autograd.grad(loss,params,retain_graph=True)])
                g=gradient(mse)
                for name,loss in losses.items():
                    h=gradient(loss)
                    rows.append(dict(arm=arm,seed=seed,batch=j,auxiliary=name,weighted_loss=loss.item(),
                        primary_grad=g.norm().item(),gradient_ratio=(h.norm()/g.norm()).item(),
                        cosine=F.cosine_similarity(g,h,dim=0).item()))
    pd.DataFrame(rows).to_csv(ROOT/'objective_gradients.csv.gz',index=False)
if __name__=='__main__':
    main()
