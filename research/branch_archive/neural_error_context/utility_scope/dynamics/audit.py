import json
from pathlib import Path
import torch
from seven_bank import SevenBank
from dataset_v5 import iterdata,file_hash
from fit_state import device
from network import *
from local_law import stencil

def main():
    device();rr,meta=next(iter(iterdata('source_selection')))
    x,b,v,y=[rr[k][:2].cuda() for k in ('x','b','v','y')]
    with torch.no_grad():
        bank=SevenBank()(x,b,v)
        f,p,t=representation(x,bank,'full');net=DefectNet('full').cuda()
        ref=issue(net,f,p,t);target=joint(y-t)
        c=net(f);g=p@p.transpose(-1,-2)/128;dot=(p*target[...,None,:]).mean(-1)
        mse=(target.square().mean(-1)-2*(c*dot).sum(-1)+(c[...,None,:]@g@c[...,None])[...,0,0]).mean()
        law=fit(x,1);d=evaluate(law,x,bank[:,:,0],1)
        alt=bank[:,:,0].clone();alt[:,:,13:]+=1.5
        causal=float((d[:,:,:13]-evaluate(law,x,alt,1)[:,:,:13]).abs().max())
        hist=representation(x,bank,'history')
        bad=bank.clone();bad[:,:,[0,3,4,6]]+=2
        h2=representation(x,bad,'history')
        result=dict(rows=meta[:2],shape=list(f.shape),gram_absolute=float((mse-(ref-y).square().mean()).abs()),
            zero_logits_convex_mean=float((ref-bank.mean(2)).abs().max()),causal_prefix_max=causal,
            history_max=max(float((a-b).abs().max()) for a,b in zip(hist,h2)),law_finite=bool(torch.isfinite(d).all()),
            feature_source=file_hash(Path(__file__).with_name('network.py')))
    assert result['gram_absolute']<1e-9 and result['history_max']==0 and causal==0
    assert result['zero_logits_convex_mean']<1e-6
    f,p,t=f.detach(),p.detach(),t.detach()
    o=torch.optim.AdamW(net.parameters(),lr=.001);logs=[]
    for i in range(8):
        o.zero_grad();a=issue(net,f,p,t);loss=(a-y).square().mean()/.02**2;loss.backward()
        logs.append([float(loss),float(net.net[0].weight.grad.norm())]);o.step()
    assert logs[1][1]>0
    result['true_window_gradients']=logs
    Path(__file__).with_name('audit.json').write_text(json.dumps(result,indent=2)+'\n')
if __name__=='__main__':main()
