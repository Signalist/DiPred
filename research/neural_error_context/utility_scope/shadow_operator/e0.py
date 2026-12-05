"""Exact reference equivalence, nonlinear gate derivative, non-leakage and real gradient flow."""
import json
import torch
from shadow_data import HERE,ROLES,get,device,HistoryReference
from shadow_net import Shadow,lift
from fast_issue import FastCombination
from dataset_v5 import iterdata

def main():
    device();ref=HistoryReference();official=FastCombination();raw,rows=next(iter(iterdata('source_selection')));x,b,v,y=[raw[k][:2].cuda() for k in ('x','b','v','y')]
    target=official.predict(x,b,v,['fforma6'])['fforma6'];f=ref(x);err=float((f-target).abs().max());assert err<2e-6
    alternate=official.predict(x,-b,-v,['fforma6'])['fforma6'];assert torch.equal(alternate,target)
    xshort=x[:,:,:8];ff8=ref(xshort)[:,:,:12];ff12=ref(x[:,:,:12])[:,:,:8]
    torch.manual_seed(3943)
    nn=Shadow('adapt').cuda()
    with torch.no_grad():
        ordered=nn(x,b,ff8,ff12,f);assert (ordered-f).abs().max()==0
        st=nn.operator(xshort,ff8);z=st['prior'];probe=torch.randn_like(z);eps=.01
        fd=(nn.predict_gate(st,z+eps*probe)-nn.predict_gate(st,z-eps*probe))/(2*eps)
        jac=st['s']*(st['amps']*(1-(st['hid']+lift(z)).tanh().square())*lift(probe)).sum(3);rel=float((jac-fd).norm()/jac.norm());assert rel<.005
        # Changing the unobserved remainder cannot enter the short-prefix function.
        alt=x.clone();alt[:,:,8:]=alt[:,:,8:].flip(2)+1;pa=nn.predict_gate(nn.operator(alt[:,:,:8],ff8),z)
        leak=float((pa-nn.predict_gate(st,z)).abs().max());assert leak==0
    opt=torch.optim.AdamW(nn.parameters(),lr=.001);trace=[]
    for k in range(16):
        p,inner,_,_,delta,_,_,_=nn(x,b,ff8,ff12,f,True);loss=(.75*(p-y).square().mean()+.25*inner)/.0004
        opt.zero_grad();loss.backward();trace.append(dict(step=k,loss=loss.item(),kernel_grad=nn.op[0].weight.grad.norm().item(),step_grad=nn.step.grad.item(),delta_rms=delta.square().mean().sqrt().item()));opt.step()
    assert trace[1]['kernel_grad']>0 and trace[1]['delta_rms']>0
    (HERE/'e0.json').write_text(json.dumps(dict(seed=3943,reference_max=err,reference_ignores_bv=True,zero_init=True,derivative_error=rel,prefix_difference=leak,real_microfit=trace),indent=2)+'\n')
if __name__=='__main__':main()
