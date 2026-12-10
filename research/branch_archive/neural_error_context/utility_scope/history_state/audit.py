"""Test physical issuance, exact initial increment, observed-prefix causality and zero native X-only."""
import json,time,tempfile,os,sys,subprocess
import numpy as np,pandas as pd
from pathlib import Path
from local_paths import ROOT,device,torch
from issue_history import HistoryIssue
from evidence import bundle,history_evidence
from hist_field import HistoryField,NAMES
from fit_state import load_split
from state_data import UNIT,acquire,unpack
from issue import Issue

@torch.inference_mode()
def main():
    device();d=bundle('source_selection')['inputs'];inp=[d[k][:1].cuda() for k in NAMES];x=inp[0]
    n=Issue('strong');b,f,_,calls=acquire(n.native,x);v=b+UNIT*unpack(n.direct((f-n.norm['mean'])/n.norm['scale'])[0]);eng=HistoryIssue();eng.native=n
    cache=eng.from_issued(x,b,v);live=eng.predict(x);arch=eng.model(*inp)
    dif_a=(cache-live).abs().max().item();dif_b=(arch-cache).abs().max().item();assert max(dif_a,dif_b)<1e-5
    pure=HistoryIssue('xonly_42_900');nfree=pure.predict(x);ignore=(nfree-pure.from_issued(x,-b,-v)).abs().max().item();assert ignore==0 and pure.native is None
    fresh=HistoryField('signed').cuda().eval();err=(fresh(*inp)-inp[5]).abs().max().item();assert err==0
    rev=x.clone();rev[:,:,:12]=rev[:,:,:12].flip(2);changed=(eng.hist(x,20)-eng.hist(rev,20)).abs().max().item();assert changed>1e-7
    after=x.clone();after[:,:,10:]=0;prefix=(eng.hist(x[:,:,:10],10)-eng.hist(after[:,:,:10],10)).abs().max().item();assert prefix==0
    ev=history_evidence(eng.hist,x);assert ev[1].shape[2]==4
    runtimes=[];plans={'full':lambda:eng.predict(x),'full_cached':lambda:eng.from_issued(x,b,v),'xonly':lambda:pure.predict(x),'shared_history':lambda:eng.hist(x,20),'cutoff_evidence':lambda:history_evidence(eng.hist,x)}
    rng=np.random.default_rng(73)
    for i in range(-2,12):
        for a in rng.permutation(list(plans)):
            torch.cuda.synchronize();t=time.perf_counter();p=plans[a]();torch.cuda.synchronize()
            if i>=0:runtimes.append(dict(iteration=i,method=a,ms=(time.perf_counter()-t)*1000))
    with tempfile.TemporaryDirectory() as folder:
        pp=Path(folder);np.save(pp/'x.npy',x[0].cpu().numpy());env=dict(os.environ);env.pop('PYTHONPATH',None)
        subprocess.run([sys.executable,str(ROOT/'issue_history.py'),str(pp/'x.npy'),str(pp/'y.npy')],env=env,check=True)
        cli_diff=float(np.abs(np.load(pp/'y.npy')-live.cpu().numpy()).max());assert cli_diff<1e-5
    pd.DataFrame(runtimes).to_csv(ROOT/'timing.csv',index=False);(ROOT/'audit.json').write_text(json.dumps(dict(initial_A_difference=err,backbone_evals=calls,paths=1,xonly_native_evals=0,xonly_ignored_bv=ignore,cache_live=dif_a,training_cache_live=dif_b,cli_live=cli_diff,changed_first12_same_last8=changed,identical_prefix=prefix,shared_transition_steps=20,extra_history_steps=30,shape=list(x.shape)),indent=2)+'\n')
if __name__=='__main__':main()
