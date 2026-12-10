"""Single bounded source-only continuation of the two locked primary checkpoints."""
import csv
import time

import numpy as np
import torch
from fit_state import device,probability
from law import Law
from fit_transport import prepare,batch_loss,validation_rows
from transport import ROOT,load_flow


def main():
    device()
    prior=Law('separable')
    train,valid=prepare('fit',prior),prepare('source_selection',prior)
    z,s,e,rows=train
    val_weights=torch.as_tensor(probability(valid[3]),dtype=torch.float32,device='cuda')
    order=np.random.default_rng(424800).choice(len(z),(2400,8),p=probability(rows))
    for arm in ['white','correlated']:
        source=Law('independent') if arm=='white' else prior
        gen=torch.Generator(device='cuda').manual_seed(42800)
        vg=torch.Generator(device='cuda').manual_seed(8241)
        vs=valid[1]
        pairs=[(source.sample(vs,1,vg)[0]/vs,
                (torch.rand(len(vs),device='cuda',generator=vg)+i)/4) for i in range(4)]
        net=load_flow(arm,'last').train().requires_grad_(True)
        opt=torch.optim.AdamW(net.parameters(),lr=.00025,weight_decay=.0001)
        clock=time.perf_counter()
        with (ROOT/f'flow_{arm}_budget.csv').open('w',newline='') as out:
            log=csv.DictWriter(out,fieldnames=['step','train_loss','grad','val_loss','seconds'])
            log.writeheader()
            for k in range(2401):
                row={'step':2400+k}
                if k%150==0:
                    row['val_loss']=(validation_rows(net,valid,pairs)@val_weights).mean().item()
                if k<2400:
                    ix=order[k]
                    start=source.sample(s[ix],1,gen)[0]/s[ix]
                    t=torch.rand(len(ix),device='cuda',generator=gen)
                    loss=batch_loss(net,z[ix],s[ix],e[ix],start,t).mean()
                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    row.update(train_loss=loss.item(),grad=torch.nn.utils.clip_grad_norm_(net.parameters(),2).item())
                    opt.step()
                row['seconds']=time.perf_counter()-clock
                log.writerow(row)
        torch.save(dict(weights=net.state_dict(),step=4800,arm=arm),ROOT/f'flow_{arm}_extended.pt')


if __name__=='__main__':main()
