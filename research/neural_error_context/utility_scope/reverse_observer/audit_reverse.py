import json
import numpy as np
import torch
from issued import HERE,Library,bundle
from train_repair import load_reverse
from reverse_net import discrepancy
from observer_field import tile,untile,prepared,output,Repair
from fit_state import device
from dataset_v5 import iterdata
from fast_issue import FastCombination
from state_data import digest

def value(x,p,net):
    n=len(x);tape=torch.cat((x[:,:,-16:],p),2)
    q=p.reshape(n,2,5,4,32,64).transpose(1,2).reshape(n*5,2,4,32,64)
    est=net(q).reshape(n,5,2,16,32,64)
    ref=torch.stack([tape[:,:,j:j+16] for j in range(0,20,4)],1)
    mask=(torch.arange(16,device=x.device)[None,:]+4*torch.arange(5,device=x.device)[:,None])<16
    return torch.stack([.5*((est-ref).square()*m[None,:,None,:,None,None]).sum()/16 for m in (mask,~mask)])

def run():
    device();torch.manual_seed(44)
    raw,rows=next(iterdata('source_selection'));x,b,v,y=(raw[k][:2].cuda() for k in ('x','b','v','y'))
    lib=Library();z=lib(x,b,v);zh=Library(True)(x)
    std=FastCombination()(x,b,v,['fforma6'])['fforma6'];assert torch.equal(std,z[:,:,0])
    net=load_reverse('expanded');p=z[:,:,5].detach()
    a,l,r=discrepancy(net,x,p,'signed')
    d=(torch.randn_like(p)*.25+a/a.square().mean().sqrt()).contiguous()
    # Central differences on actual physical input; larger than float32 summation noise.
    step=3.e-6
    with torch.no_grad():
        direct=(value(x,p+step*d,net)-value(x,p-step*d,net))/(2*step)
        deriv=-torch.stack([(g*d).sum() for g in (a,l)])
    rel=(deriv-direct).abs()/torch.maximum(deriv.abs(),direct.abs()).clamp_min(1e-6)
    assert max(rel)<.035,(deriv,direct)
    assert torch.equal(untile(tile(p)),p)
    f,dirs,base=prepared(x,z,net,'signed')
    nh=Repair('signed').cuda();pred=output(nh,f,dirs,base);assert torch.equal(pred,base)
    opt=torch.optim.Adam(nh.parameters(),lr=.001);gg=[]
    for k in range(4):
        risk=(output(nh,f,dirs,base)-y).square().mean()/.001
        opt.zero_grad();risk.backward();gg.append(float(nh.mlp[0].weight.grad.norm()));opt.step()
    assert gg[1]>0
    cx=prepared(x,z,net,'history');cz=prepared(x,zh,net,'history')
    for u,v in zip(cx,cz):assert torch.allclose(u,v,rtol=8e-5,atol=1e-5),(u-v).abs().max()
    e=tile(y-base);q=nh(f);g=dirs@dirs.transpose(-1,-2)/512;dot=(dirs*e[...,None,:]).mean(-1)
    actual=(output(nh,f,dirs,base)-y).square().mean()
    reduced=(e.square().mean(-1)-2*(q*dot).sum(-1)+(q[...,None,:]@g@q[...,None])[...,0,0]).mean()
    assert torch.allclose(actual,reduced,rtol=2e-5,atol=1e-9)
    report=dict(rows=rows[:2],input_sha=digest(x),gradient_rel=rel.tolist(),grad_hidden_steps=gg,initial_max=0.,loss_gram_error=float((actual-reduced).abs()),fforma_max=float((std-z[:,:,0]).abs().max()),history_max=[float((u-v).abs().max()) for u,v in zip(cx,cz)],action_shape=list(dirs.shape),feature_shape=list(f.shape))
    (HERE/'audit.json').write_text(json.dumps(report,indent=2)+'\n');print(report,flush=True)
if __name__=='__main__':run()
