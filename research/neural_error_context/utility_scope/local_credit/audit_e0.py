"""Verify lawful inference, squared-error sufficient statistics, and numerical geometry."""
import json
import torch
from local_credit_model import HERE,Library,tiles,undo,perpendicular,features,Coeff
from issue_credit import LocalIssue
from history_issue import HistoryLocalIssue
from dataset_v5 import iterdata
from fit_state import device
from prepare_credit import intervals

@torch.inference_mode()
def audit():
    raw,_=next(iter(iterdata('source_selection')));x,b,v,y=[raw[k][:2].cuda() for k in ('x','b','v','y')]
    lib=Library();base,rawdir=lib(x,b,v);asbatch=tiles(rawdir,'local');p=perpendicular(asbatch);f=features(x,base,p)
    e=tiles((y-base).unsqueeze(1),'local');g,a=intervals(e,p);idx=[4,5,6,7]
    net=Coeff('signed').cuda();zero=net(f[:,:,idx]);assert not zero.any()
    c=.5*torch.randn_like(zero);direct=base+undo((p[:,:,idx]*c[...,None]).sum(2))
    gm=g[:,:,idx,:][:,:,:,idx];aa=a[:,:,idx]
    analytic=(e.square().mean(-1).squeeze(2)-2*(c*aa).sum(2)+(c[:,:,:,None].transpose(-1,-2)@gm@c[:,:,:,None]).squeeze(-1).squeeze(-1)).mean(1)
    physical=(direct-y).square().flatten(1).mean(1)
    worst=(analytic-physical).abs().max().item()
    assert worst<1e-8
    full=LocalIssue(('history4','extra1','extra4'));part=HistoryLocalIssue()
    A=full(x,b,v);P=part(x)
    diff={k:(A[k]-P[k]).abs().max().item() for k in P}
    obs=asbatch[:,:,:4];native=p[:,:,4:5]
    er=obs.square().mean(-1)*native.square().mean(-1);dot=(obs*native).mean(-1)
    cos=dot.abs()/er.clamp_min(1e-20).sqrt()
    for k in diff:assert diff[k]<3e-5,(k,diff[k])
    restore=(undo(asbatch[:,:,1])-rawdir[:,1]).abs().max().item()
    assert restore==0
    (HERE/'information_flow.json').write_text(json.dumps(dict(zero_increment_max=zero.abs().max().item(),tile_reconstruction=restore,physical_gram_mse_max_error=worst,history_only_same_size_batch_max_error=diff,truncated_projection_absolute_cosine_mean=cos.mean().item(),truncated_projection_absolute_cosine_max=cos.max().item()),indent=2)+'\n')
if __name__=='__main__':device();torch.set_num_threads(1);audit()
