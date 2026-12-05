"""Validate the callable's x/b/v identity and test the actual one-trajectory CLI."""
import argparse,json,time,subprocess,tempfile,os,sys
import numpy as np,pandas as pd
from pathlib import Path
from io_mixed import HERE,torch,device
from issue_mixed import MixedIssue
from fit_state import load_split
from state_data import acquire,UNIT,unpack
@torch.inference_mode()
def main(tag,stage):
    device();reg=stage+'_freeze.json';x=load_split('source_selection')['x'][:1].cuda();issue=MixedIssue(tag,reg);n=issue.native;b,f,_,calls=acquire(n.native,x);v=b+UNIT*unpack(n.direct((f-n.norm['mean'])/n.norm['scale'])[0]);direct=issue.f.predict(x,b,v);live=issue.predict(x);maxdiff=(live-direct).abs().max().item();assert maxdiff<1e-5 and direct.isfinite().all()
    pure=MixedIssue(tag.replace('signed','xonly'),reg);assert pure.native is None;err=(pure.f.predict(x,None,None)-pure.f.predict(x,-b,-v)).abs().max().item();assert err==0
    rows=[];fn={'complete':lambda:issue.predict(x),'cached_xbv':lambda:issue.f.predict(x,b,v),'spectral_history':lambda:issue.f.ref.spec(x),'xonly_retrained':lambda:pure.predict(x)};rng=np.random.default_rng(6013)
    for k in range(-2,15):
        for name in rng.permutation(list(fn)):
            torch.cuda.synchronize();t=time.perf_counter();out=fn[name]();torch.cuda.synchronize();assert out.isfinite().all()
            if k>=0:rows.append(dict(rep=k,arm=name,ms=(time.perf_counter()-t)*1000))
    with tempfile.TemporaryDirectory() as folder:
        p=Path(folder);np.save(p/'x.npy',x[0].cpu().numpy());env=dict(os.environ);env.pop('PYTHONPATH',None);subprocess.run([sys.executable,str(HERE/'issue_mixed.py'),str(p/'x.npy'),str(p/'y.npy'),'--tag',tag,'--registry',reg],env=env,check=True);assert np.load(p/'y.npy').shape==tuple(x.shape)
    pd.DataFrame(rows).to_csv(HERE/(stage+'_timings.csv'),index=False);(HERE/(stage+'_audit.json')).write_text(json.dumps(dict(tag=tag,native_evals=calls,trajectories=1,shape=list(x.shape),cached_vs_cli_max=maxdiff,xonly_q_difference=err,xonly_denoising=0),indent=2)+'\n')
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--tag',default='mixed_signed_42_1500');a.add_argument('--stage',default='first');args=a.parse_args();main(args.tag,args.stage)
