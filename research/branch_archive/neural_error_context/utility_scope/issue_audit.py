"""Real-prefix end-to-end equivalence, denoiser counts and deployment timing."""
import json
import statistics
import sys
import time
from pathlib import Path
import torch
from score_panel import ROOT
sys.path.insert(0,str(ROOT/'fixed_center'))
from issue_fixed import FixedIssue,FixedHead
from scope_issue import LawIssue
from issue_matched import MatchedAffineIssue
from seven_bank import SevenBank
from network import representation,issue
from dataset_v5 import iterdata
from fit_state import device
from state_data import digest,acquire,unpack,UNIT,LinearStageRelease
@torch.inference_mode()
def main():
    device()
    raw,rows=next(iterdata('source_selection'))
    x,b,v=(raw[k][:1].cuda() for k in ('x','b','v'))
    bank=SevenBank()(x,b,v)
    full=LawIssue();hist=LawIssue('history');fixed=FixedIssue()
    head=FixedHead();aff=MatchedAffineIssue(1200)
    f,p,base=representation(x,bank,'full')
    fh,ph,bh=representation(x,bank,'history')
    expected={'joint':issue(full.head,f,p,base),'history':issue(hist.head,fh,ph,bh),'fixed':head.from_features(aff.from_fields(x,bank),f,p)}
    ob,feat,_,n=acquire(fixed.native.native,x.contiguous(),LinearStageRelease())
    ov=ob+UNIT*unpack(fixed.native.direct((feat-fixed.native.norm['mean'])/fixed.native.norm['scale'])[0])
    same=SevenBank()(x,ob,ov)
    ff,pp,_=representation(x,same,'full')
    exact_head=head.from_features(aff.from_fields(x,same),ff,pp)
    out={}
    for name,model in [('joint',full),('history',hist),('fixed',fixed)]:
        out[name]={};calls=[]
        h=None
        if model.native is not None:
            h=model.native.native.net.net.out.register_forward_hook(lambda net,args,res:calls.append(int(res.shape[0])))
        times=[]
        for i in range(8):
            torch.cuda.synchronize();start=time.perf_counter()
            z=model(x)
            torch.cuda.synchronize()
            if i>1:times.append((time.perf_counter()-start)*1000)
        if h is not None:h.remove()
        assert sum(calls)==(0 if name=='history' else 32)
        dif=float((z-expected[name]).abs().max())
        if name=='fixed':
            same_diff=float((z-exact_head).abs().max())
            assert torch.allclose(z,exact_head,atol=2e-6,rtol=1e-5),(name,same_diff)
        else:same_diff=None
        phys_rms=float((z-expected[name]).square().mean().sqrt())
        assert phys_rms<5.e-6,(name,phys_rms)
        out[name]=dict(warmup=2,timing_runs=6,ms=times,median_ms=statistics.median(times),
                       archive_batch_peak_difference=dif,archive_batch_rms_difference=phys_rms,
                       fixed_same_singleton_batch_peak_difference=same_diff,native_denoises_per_window=sum(calls)//8,
                       head_params=sum(q.numel() for q in (head.inc if name=='fixed' else model.head).parameters()))
    out.update(gpu=torch.cuda.get_device_name(),history_sha=digest(x),source=rows[0])
    (ROOT/'issue_audit.json').write_text(json.dumps(out,indent=2)+'\n')
if __name__=='__main__':main()
