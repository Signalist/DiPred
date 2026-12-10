"""Retrained flow using the same condition encoder fed an all-zero tensor."""
import csv
import json
from pathlib import Path
import time

import numpy as np
import torch
from fit_state import device,probability
from fit_transport import prepare,validation_rows,batch_loss,optimizer
from law import Law
from transport import ROOT,ResidualVelocity,draw


class NullVelocity(ResidualVelocity):
    def encode(self,z,scale):
        # Keep the layer's trainable biases and boundary effects. Observation,
        # reference and log scale carry no sample-specific signal through it.
        context=z.new_zeros(len(z),162,*z.shape[-2:])
        return self.condition(context)


def load_null_flow(device='cuda'):
    net=NullVelocity().to(device)
    ck=torch.load(ROOT/'flow_null_best.pt',map_location=device)
    net.load_state_dict(ck['weights'])
    return net.eval().requires_grad_(False)


def main():
    device()
    prior=Law('separable')
    z,s,e,rows=prepare('fit',prior)
    valid=prepare('source_selection',prior)
    zs,ss,_,vr=valid
    val_p=torch.as_tensor(probability(vr),dtype=torch.float32,device='cuda')
    order=np.random.default_rng(42).choice(len(z),(2400,8),p=probability(rows))
    gen=torch.Generator(device='cuda').manual_seed(15942)
    vg=torch.Generator(device='cuda').manual_seed(8241)
    pairs=[(prior.sample(ss,1,vg)[0]/ss,(torch.rand(len(zs),device='cuda',generator=vg)+i)/4)
           for i in range(4)]
    torch.manual_seed(42)
    net=NullVelocity().cuda()
    opt=optimizer(net)
    fields=['step','seconds','train_velocity_mse','grad','condition_grad','val_velocity_mse',
            'val_t0','val_t1','val_t2','val_t3','lr']
    best=float('inf')
    start=time.perf_counter()
    with (ROOT/'flow_null_train.csv').open('w',newline='') as out:
        writer=csv.DictWriter(out,fieldnames=fields)
        writer.writeheader()
        for j in range(2401):
            lr=.001 if j<1600 else .00025
            row=dict(step=j,lr=lr)
            if j%150==0:
                stages=validation_rows(net,valid,pairs)@val_p
                value=stages.mean().item()
                row.update(val_velocity_mse=value,**{f'val_t{i}':x for i,x in enumerate(stages.tolist())})
                if value<best:
                    best,selected=value,j
                    torch.save(dict(weights=net.state_dict(),step=j,arm='correlated-null',loss=value),
                               ROOT/'flow_null_best.pt')
            if j<2400:
                ix=order[j]
                for group in opt.param_groups:group['lr']=lr
                a=prior.sample(s[ix],1,gen)[0]/s[ix]
                t=torch.rand(len(ix),device='cuda',generator=gen)
                loss=batch_loss(net,z[ix],s[ix],e[ix],a,t).mean()
                opt.zero_grad(set_to_none=True)
                loss.backward()
                grad=torch.nn.utils.clip_grad_norm_(net.parameters(),2)
                row.update(train_velocity_mse=loss.item(),grad=grad.item(),condition_grad=net.condition[0].weight.grad.norm().item())
                opt.step()
            row['seconds']=time.perf_counter()-start
            writer.writerow(row)
    # Same s and e0, two different legal contexts must give identical samples.
    released=load_null_flow()
    draw0=prior.sample(ss[:2],2,vg)
    first=draw(released,zs[:2],ss[:2],draw0)
    swap=draw(released,zs[2:4],ss[:2],draw0)
    assert torch.equal(first,swap)
    (ROOT/'flow_null_fit.json').write_text(json.dumps(dict(arm='correlated-null',steps=2400,seed=42,selected=selected,
        source_val=best,seconds=time.perf_counter()-start,identical_output_after_condition_swap=True),indent=2)+'\n')


if __name__=='__main__':main()
