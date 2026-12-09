"""Live issue ordering, causal perturbations, cached replay parity and native cost on source."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import numpy as np
import torch

def child(root,tmp):
    from research.temporal_residual.deploy import Predictor
    from live_b import BForecast
    from overlap_kernel import queries,inputs
    seq=torch.from_numpy(np.load(tmp/'uv.npy')).cuda()
    strong=torch.load(tmp/'cl.pt').cuda()
    expected=torch.load(tmp/'ts.pt')
    out=Path(os.environ.get('DIPRED_CLOSED_LOOP_OUT',root/'research/closed_loop_training/results'))
    weights=torch.load(out/'staggered-B.pt')['late_only/42'].cuda()
    qw=torch.load(out/'substeps-B.pt')['stop/42'].cuda()
    ref=Predictor('lttta',7)
    native=(ref.net.base if ref.stateful else ref.net).native
    stats={}
    for arm,w in [('late_only',weights),('stop',qw)]:
        a=BForecast(ref,native,seq[:,:,:20],w,arm)
        calls=[]
        hook=native.register_forward_hook(lambda m,args,y:calls.append(len(y)))
        issued=[];clerr=[];replay=[];times=[]
        for j in range(9):
            h=a.h.clone()
            torch.cuda.synchronize();t=time.monotonic()
            p=a.issue()
            torch.cuda.synchronize();times.append(time.monotonic()-t)
            issued.append(p.cpu());clerr.append(float((ref.pending-strong[:,j]).abs().max()))
            if j==0:
                for illegal,err in ((a.issue,RuntimeError),(lambda:a.reveal(seq[:,:,:1]),ValueError)):
                    try:illegal()
                    except err:pass
                    else:raise AssertionError('invalid operation accepted')
            a.reveal(seq[:,:,20*j+20:20*j+40])
        hook.remove()
        for j in range(9):
            h=seq[:,:,20*j:20*j+20];s=strong[:,j]
            with torch.no_grad():
                if arm=='late_only':
                    v=inputs(queries(native,None,h,s),'late_only',None,j)
                    p=s+(v@w).reshape(len(s),32,64,2,20).permute(0,3,4,1,2)
                else:
                    from overlap_kernel import issue
                    p=issue(native,h,s,w,'stop')
            replay.append(float((issued[j].cuda()-p).abs().max()))
        ts_err=float((torch.stack(issued,1)-expected[arm]).abs().max())
        assert ts_err<1.e-6
        a=BForecast(ref,native,seq[:,:,:20],w,arm)
        mutation=[]
        for j in range(9):
            p=a.issue()
            mutation.append(float((p-issued[j].cuda()).abs().max()))
            p.add_(1.)
            truth=seq[:,:,20*j+20:20*j+40]
            a.reveal(truth+(.001 if j==7 else 0))
        assert max(mutation[:8])==0 and mutation[8]>0 and max(replay)<1e-6 and max(clerr)<1e-6
        stats[arm]=dict(cross_checkout_max=ts_err,online_reference_max=max(clerr),offline_online_max=max(replay),
            changed_return_tensor_and_reveal8=mutation,native_sample_calls=sum(calls),
            total_issues=9*len(seq),issue_seconds=sum(times),batch=len(seq),partial_and_double_issue_rejected=True)
    (out/'live-B.json').write_text(json.dumps(stats,indent=2)+'\n')

def main():
    from .core import ROOT,OUT,cases,Endpoints
    from .overlap_kernel import inputs,queries,issue
    from .cl_tape import tape,PIN
    checkout=Path(os.environ.get('DIPRED_CL_CHECKOUT',ROOT/'.cache/physical-state-cl')).resolve()
    assert subprocess.check_output(['git','-C',str(checkout),'rev-parse','HEAD'],text=True).strip()==PIN
    seq,rows=cases('selection')
    fields=tape(seq,rows)
    with tempfile.TemporaryDirectory(dir=ROOT/'.cache/closed-loop-training') as tmp:
        ep=Endpoints()
        weights=torch.load(OUT/'staggered-B.pt',map_location='cuda')['late_only/42']
        short=torch.load(OUT/'substeps-B.pt',map_location='cuda')['stop/42']
        expected={'late_only':[],'stop':[]}
        with torch.no_grad():
            for j in range(9):
                h=seq[:5,:,20*j:20*j+20].cuda();s=fields[:5,j].cuda()
                v=inputs(queries(ep.n,None,h,s),'late_only',None,j)
                d=(v@weights).reshape(len(h),32,64,2,20).permute(0,3,4,1,2)
                expected['late_only'].append((s+d).cpu())
                expected['stop'].append(issue(ep.n,h,s,short,'stop').cpu())
        torch.save({k:torch.stack(v,1) for k,v in expected.items()},Path(tmp)/'ts.pt')
        p=Path(tmp);np.save(p/'uv.npy',seq[:5].numpy());torch.save(fields[:5],p/'cl.pt')
        env=os.environ.copy();env['PYTHONPATH']=str(checkout)+os.pathsep+str(ROOT.parent/'Forecast/Runtime/.deps')
        subprocess.run([sys.executable,__file__,str(ROOT),str(p)],cwd=checkout,env=env,check=True)

if __name__=='__main__':
    if len(sys.argv)==3:child(Path(sys.argv[1]),Path(sys.argv[2]))
    else:main()
