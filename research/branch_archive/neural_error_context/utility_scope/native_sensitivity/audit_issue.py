"""Count actual native stages and compare full physical field MSE to the sufficiency-statistic fit."""
import json,time,tempfile,subprocess,sys,os
from pathlib import Path
import pandas as pd,numpy as np,torch
from sv_paths import HERE,sha,source
from issue_sensitivity import SensitivityIssue

def main():
    models=('affine','physical','vjp','jvp')
    files=['readouts.pt','tangent_readouts.pt','native_vjp.py','tangent.py','features.py','fit.py','fit_tangent.py','issue_sensitivity.py','e0.json','tangent_e0.json']
    (HERE/'source_lock.json').write_text(json.dumps({k:sha(HERE/k) for k in files},indent=2)+'\n')
    d=source('source_selection');x=d['x'][:1].cuda();y=d['y'][:1].cuda();r=d['rows'][0];nets={k:SensitivityIssue(k) for k in models};counts={k:[] for k in models};hooks=[]
    for k,m in nets.items():
        def hook(n,args,tag=k):counts[tag].append(int(args[1][0]))
        hooks.append(m.native.net.net.register_forward_pre_hook(hook))
    times=[];risks={};rng=np.random.default_rng(573)
    for rep in range(-2,10):
        for mode in rng.permutation(list(models)):
            torch.cuda.synchronize();t=time.perf_counter();p=nets[mode].predict(x);torch.cuda.synchronize();ms=(time.perf_counter()-t)*1000
            assert counts[mode][-4:]==[99,66,33,0];assert len(counts[mode])==(rep+3)*4
            if rep>=0:times.append(dict(rep=rep,mode=mode,batch_size=1,ms=ms,denoise=4,vjp=2 if mode=='vjp' else 0,jvp=int(mode=='jvp')))
            risks[mode]=(p-y).square().mean().item()
    for h in hooks:h.remove()
    errors={}
    for mode,path,name in [('physical','window_metrics.csv.gz','physical'),('vjp','window_metrics.csv.gz','native'),('jvp','tangent_windows.csv.gz','jvp_basis')]:
        f=pd.read_csv(HERE/path);f=f[(f.role=='source_selection')&(f.file==r['file'])&(f.origin==r['origin'])&(f.arm==name)&(f.segment=='full')]
        if 'penalty' in f:f=f[f.penalty==.03]
        assert len(f)==1;errors[mode]=abs(risks[mode]-float(f.iloc[0].mse));assert errors[mode]<3e-8
    with tempfile.TemporaryDirectory() as tmp:
        path=Path(tmp);np.save(path/'x.npy',x.cpu().numpy());env=dict(os.environ);env.pop('PYTHONPATH',None)
        subprocess.run([sys.executable,str(HERE/'issue_sensitivity.py'),str(path/'x.npy'),str(path/'p.npy')],env=env,check=True)
        pred=np.load(path/'p.npy');expect=nets['vjp'].predict(x).cpu().numpy();cli_max=float(np.abs(pred-expect).max());print('CLI max absolute delta',cli_max,flush=True);assert cli_max<1.e-6
    pd.DataFrame(times).to_csv(HERE/'issue_timings.csv',index=False)
    (HERE/'issue_audit.json').write_text(json.dumps(dict(example=r,physical_MSE=risks,scoring_error=errors,cli_max_abs=cli_max,stages=[99,66,33,0],shape=list(x.shape)),indent=2)+'\n')
if __name__=='__main__':main()
