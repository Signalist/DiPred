"""Validate source-side sufficient statistics, gradient flow and a standalone raw-X call."""
import json
import time
import torch
from fit_state import device,path
from dataset_v5 import ROOT,file_hash,iterdata,Reference
from projected_issue import Projected,ProjectedIssue,geometry,representations,SpectralHistory,blocks,field
from spectral_state import SpectralIssue
from state_data import Native,LinearStageRelease,acquire,unpack,UNIT

def main():
    from fit_state import WEIGHTS,restored
    from state_data import CHECKPOINT,OUT
    device()
    # A deterministic subset of already opened source validation; no target enters an input method.
    batch,meta=next(iter(iterdata('source_selection')))
    x,b,v,y=[batch[k][:3].cuda() for k in ('x','b','v','y')]
    hist=SpectralHistory();ref=Reference();q=ref(x,b,v);h,e,s,d,qd,par,n=geometry(hist,x,q)
    f,u,sc=representations(x,h,e,s,d,qd,par,n,'signed')
    f,u,sc,s,q,par,n=[t.detach() for t in (f,u,sc,s,q,par,n)]
    torch.manual_seed(42);model=Projected('signed').cuda()
    result={}
    result['shape']=list(x.shape);result['first_source_files']=[r['file'] for r in meta[:3]]
    result['initial_increment']=float(model(f,sc).abs().max())
    result['block_roundtrip']=float((field(blocks(x))-x).abs().max())
    result['spectral_no_native_equality']=float((s-SpectralIssue('x_only',42,'orig')(x,b,v)).abs().max())
    result['proj_orthogonality_relative']=float(((par*n).sum(-1).abs()/(par.square().sum(-1)*n.square().sum(-1)).clamp_min(1e-22).sqrt()).quantile(.99))
    opt=torch.optim.AdamW(model.parameters(),lr=.001)
    gs=[]
    for i in range(4):
        a=model(f,sc);p=s+field((a[...,None]*u).sum(-2));loss=(p-y).square().mean()/.02**2
        opt.zero_grad();loss.backward();gs.append(dict(loss=float(loss),readout=float(model.net[-1].weight.grad.norm()),inner=float(model.net[0].weight.grad.norm())));opt.step()
    result['gradients']=gs
    with torch.no_grad():
        a=model(f,sc);pred=s+field((a[...,None]*u).sum(-2));target=blocks(y-s)
        gram=u@u.transpose(-1,-2)/128;dot=(u*target[...,None,:]).mean(-1)
        approx=(target.square().mean(-1)-2*(a*dot).sum(-1)+(a[...,None,:]@gram@a[...,None])[...,0,0]).mean()
        result['gram_mse_abs_error']=float((approx-(pred-y).square().mean()).abs())
        net=ProjectedIssue('signed','orig',42)
        together=net(x,b,v);separate=torch.cat([net(xx,bb,vv) for xx,bb,vv in zip(x.split(1),b.split(1),v.split(1))])
        result['cross_sample_max']=float((together-separate).abs().max())
        native=Native();linear=LinearStageRelease();direct=restored('direct_long',42);norm=torch.load(WEIGHTS/'normalization.pt',map_location='cuda')
        def issue():
            bb,ff,_,calls=acquire(native,x[:1],linear)
            vv=bb+UNIT*unpack(direct((ff-norm['mean'])/norm['scale'])[0]);return bb,vv,calls
        bb,vv,calls=issue()
        result['same_history_replay_max_b']=float((bb-b[:1]).abs().max());result['same_history_replay_max_v']=float((vv-v[:1]).abs().max());result['four_denoises']=calls
        result['sample_mismatch']=float((net(x,b.roll(1,0),v.roll(1,0))-together).square().mean())
        times={}
        for name,func in [('history',lambda:hist(x[:1])),('project_increment_with_history_and_q',lambda:net(x[:1],b[:1],v[:1])),('native_and_direct',issue)]:
            func();torch.cuda.synchronize();measure=[]
            for _ in range(15):
                t=time.perf_counter();func();torch.cuda.synchronize();measure.append(1000*(time.perf_counter()-t))
            times[name]=measure
        result['milliseconds_batch_one_shared_gpu']=times
    result['hashes']={str(p.name):file_hash(p) for p in (CHECKPOINT,WEIGHTS/'normalization.pt',path('direct_long',42),path('simple_fit',42),OUT/'cache.json',ROOT/'projected_issue.py',ROOT/'project_train.py',ROOT/'project_signed_orig_42.pt')}
    (ROOT/'project_audit.json').write_text(json.dumps(result,indent=2)+'\n')
    assert result['initial_increment']==0 and result['block_roundtrip']==0 and result['spectral_no_native_equality']<1e-6
    assert result['gram_mse_abs_error']<1e-9 and gs[1]['inner']>0 and result['four_denoises']==4
    assert result['cross_sample_max']<5e-5 and result['same_history_replay_max_b']<1e-5 and result['same_history_replay_max_v']<1e-5
if __name__=='__main__':main()
