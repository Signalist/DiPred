import argparse
import json
import numpy as np
import pandas as pd
import torch
from common import load,UNIT
from fit_state import device,probability
from context_net import ROOT,ContextNet,predict

def target(data,task):
    e=data['e'].cuda()
    if task=='risk':
        return e.abs()
    if task=='raw':
        return e+UNIT*data['z'][:,82:].cuda().reshape_as(e)
    return e

def train(arm,task,seed,steps,tr,va,small=False,output=ROOT):
    x,y,p=tr
    xv,yv,pv=va
    if small:
        ix=[0,len(y)-1]
        x,y,p=x[ix],y[ix],np.ones(2)/2
    vw=torch.tensor(pv,dtype=torch.float32,device='cuda')
    torch.manual_seed(seed)
    net=ContextNet(arm).cuda()
    anchored=arm in ('Ganch','Panch')
    if anchored:
        net.local.load_state_dict(torch.load(ROOT/'mean_L_42.pt')['model'])
    opt=torch.optim.AdamW(net.parameters(),lr=.001,weight_decay=.0001)
    order=np.random.default_rng(seed).choice(len(x),(steps,8),p=p)
    best=np.inf
    best_nonzero=np.inf
    logs=[]
    tag=f'{task}_{arm}_{seed}'
    if small:tag='tiny_'+tag
    for j in range(steps+1):
        row=dict(step=j)
        if j%75==0 or j==steps:
            with torch.no_grad():
                pred=torch.cat([predict(net,part,task) for part in xv.split(8)])
                curve=vw@(pred-yv).square().mean((1,3,4))
                val=curve.mean().item()
                row.update(val=val,val_first=curve[0].item(),val_late=curve[-5:].mean().item())
                if val<best:
                    best=val
                    if not small:
                        torch.save(dict(model=net.state_dict(),step=j,task=task,arm=arm,seed=seed),output/(tag+'.pt'))
                if not small and j and val<best_nonzero and task=='extended':
                    best_nonzero=val
                    torch.save(dict(model=net.state_dict(),step=j,task=task,arm=arm,seed=seed),output/f'nonzero_{arm}_{seed}.pt')
                if task!='risk' and j==0:
                    if anchored:
                        torch.testing.assert_close(pred,torch.cat([net.local(b) for b in xv.split(8)]))
                    else:assert pred.abs().max()==0
        if j<steps:
            if task=='extended' and j==1800:
                for group in opt.param_groups:group['lr']=.00025
            ids=order[j]
            d=predict(net,x[ids],task)
            error=(d-y[ids])/UNIT
            loss=error.square().mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            row.update(mse=loss.item()*UNIT**2,first=error[:,:,0].square().mean().item()*UNIT**2,
                late=error[:,:,-5:].square().mean().item()*UNIT**2,power=d.square().mean().item(),
                grad=float(torch.nn.utils.clip_grad_norm_(net.parameters(),2)))
            if hasattr(net,'context') and arm not in ('patch','Panch'):
                row['context_grad']=net.context.mix[0].weight.grad.norm().item()
            opt.step()
        logs.append(row)
    if task=='extended':
        torch.save(dict(model=net.state_dict(),step=steps,arm=arm,seed=seed),output/f'last_{arm}_{seed}.pt')
    pd.DataFrame(logs).to_csv(output/(tag+'_train.csv.gz'),index=False)
    if small:
        assert np.mean([r['mse'] for r in logs[-11:-1]])<np.mean([r['mse'] for r in logs[:10]])
        assert logs[1]['context_grad']>0
        check_remote(net,x[:1])
    print(tag,steps,best,flush=True)

def check_remote(net,x):
    proofs={}
    for arm,model in [('G',net),('L',ContextNet('L').cuda()),('Lwide',ContextNet('Lwide').cuda())]:
        if arm!='G':
            with torch.no_grad():model.head.weight.normal_(0,.01)
        z=x.detach().requires_grad_(True)
        value=model(z)[0,0,9,16,40]
        g=torch.autograd.grad(value,z)[0][0,2:42]
        far=g[...,:16].abs().sum().item()
        proofs[arm]=dict(far=far,total=g.abs().sum().item())
        assert (far>0)==(arm=='G')
    (ROOT/'tiny_information.json').write_text(json.dumps(proofs,indent=2)+'\n')

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('task',choices=['mean','raw','risk','extended','anchor'])
    p.add_argument('arms',nargs='+')
    p.add_argument('--seeds',nargs='+',type=int,default=[42])
    p.add_argument('--steps',type=int,default=1800)
    p.add_argument('--tiny',action='store_true')
    a=p.parse_args()
    device()
    torch.backends.cudnn.allow_tf32=True
    def arrays(role):
        d=load(role)
        return d['z'].cuda(),target(d,a.task),probability(d['rows'])
    tr,va=arrays('fit'),arrays('source_selection')
    for s in a.seeds:
        for arm in a.arms:train(arm,a.task,s,a.steps,tr,va,a.tiny)
