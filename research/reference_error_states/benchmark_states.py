"""Train-only conditional frequency tables for comparison with neural state probabilities."""
import torch
from fit_state import device,probability
from common import ROOT,load,states,threshold,UNIT

def codes(z,tau,kind):
    n=len(z)
    rms=z[:,2:42].reshape(n,2,20,32,64).square().mean(2,keepdim=True).sqrt()*UNIT/tau
    val=z[:,42:82].reshape(n,2,20,32,64)*UNIT/tau
    amp=torch.bucketize(rms.contiguous(),rms.new_tensor([.5,1.,2.])).expand_as(val)
    ref=torch.bucketize(val.contiguous(),val.new_tensor([-1.,-.25,.25,1.]))
    group=(amp if kind in ('amplitude','both') else 0*amp)*5+(ref if kind in ('current','both') else 0*ref)
    ct=torch.arange(40,device=z.device).reshape(1,2,20,1,1)
    return ct*20+group

@torch.inference_mode()
def main():
    device()
    raw=load('fit')
    pr=probability(raw['rows'])
    tau=threshold()
    priors=torch.load(ROOT/'train_priors.pt')['prior'].cuda()
    tables={}
    for kind in ('amplitude','current','both'):
        counts=torch.zeros(2400,dtype=torch.float64,device='cuda')
        for i in range(0,len(pr),10):
            ix=slice(i,i+10)
            z,e=(raw[k][ix].cuda() for k in ('z','e'))
            code=codes(z,tau,kind)*3+states(e,tau)
            weight=torch.as_tensor(pr[ix]*len(pr),device='cuda')[:,None,None,None,None].expand_as(code)
            counts+=torch.bincount(code.flatten(),weight.flatten(),minlength=2400)
        count=counts.reshape(2,20,20,3)+priors[:,:,None]*10
        tables[kind]=(count/count.sum(-1,keepdim=True)).reshape(800,3).float().cpu()
    torch.save(tables,ROOT/'conditional_priors.pt')
if __name__=='__main__':
    main()
