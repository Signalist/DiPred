"""Count real backbone calls, verify centers, local updates, live-vs-cached risks and CLI."""
import json,time,sys,tempfile,subprocess,os
from pathlib import Path
import pandas as pd,numpy as np,torch
from shadow_data import HERE,device,get,sha
from issue_shadow import ShadowIssue
from dataset_v5 import iterdata
from flow import Native


@torch.inference_mode()
def main():
    device();pay,rs=next(iter(iterdata('source_selection')));x,b,v=[pay[k][:1].cuda() for k in ('x','b','v')]
    methods={};records={}
    for center in ['fforma6','strong']:
        folder=HERE if center=='fforma6' else HERE/'strong';reg=json.loads((folder/'freeze.json').read_text())
        for arm in ['adapt','no_update','history_active']:
            tag=arm+'_42_900'
            if tag not in reg['models']:continue
            methods[center+'_'+arm]=ShadowIssue(tag,center)
    timings=[];rng=np.random.default_rng(891)
    for name,obj in methods.items():
        if obj.arm not in ('history','history_active'):
            obj.native=Native();calls=[];hk=obj.native.net.net.register_forward_pre_hook(lambda m,inp:calls.append(int(inp[1][0])))
        else:calls=[];hk=None
        observed=obj.predict(x);cached=obj.from_fields(x,b,v);dv=(observed-cached).abs().max().item();assert dv<2e-5
        if hk:hk.remove();assert calls==[99,66,33,0]
        else:assert obj.native is None and (cached-obj.from_fields(x,-b,-v)).abs().max().item()==0
        rec=rs[0];folder=HERE/'strong' if name.startswith('strong') else HERE
        d=pd.read_csv(folder/(obj.arm+'_42_900_windows.csv'));du=d[(d.role=='source_selection')&(d.file==rec['file'])&(d.origin==rec['origin'])];assert len(du)==1
        outer=(observed-pay['y'][:1].cuda()).square().mean().item();delta=abs(outer-float(du.mse.iloc[0]));assert delta<2e-8
        records[name]=dict(stages=calls,cache_max=dv,cached_measurement_error=delta)
    for rep in range(-1,8):
        for name in rng.permutation(list(methods)):
            net=methods[name];torch.cuda.synchronize();t=time.perf_counter();pred=net.predict(x);torch.cuda.synchronize()
            if rep>=0:timings.append(dict(rep=rep,method=name,ms=(time.perf_counter()-t)*1000))
    pp=methods['fforma6_adapt']
    with tempfile.TemporaryDirectory() as td:
        path=Path(td);np.save(path/'x.npy',x.cpu().numpy());env=dict(os.environ);env.pop('PYTHONPATH',None);subprocess.run([sys.executable,str(HERE/'issue_shadow.py'),str(path/'x.npy'),str(path/'p.npy')],env=env,check=True);delta=float(np.abs(np.load(path/'p.npy')-pp.predict(x).cpu().numpy()).max());assert delta<1e-6
    (HERE/'issue_audit.json').write_text(json.dumps(dict(source_example=rs[0],real=records,cli_max=delta),indent=2)+'\n');pd.DataFrame(timings).to_csv(HERE/'issue_cost.csv',index=False)
if __name__=='__main__':main()
