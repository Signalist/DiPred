"""Four source splits only, one native path and two source-independent VJPs for each window."""
import argparse,hashlib,json,time,os,inspect
import pandas as pd,numpy as np,torch
from flow import Native,CHECKPOINT
from fit_state import device
from sv_paths import HERE,CONTROLS,ALLOWED,source,sha
from native_vjp import Sensitivity
from features import enc,targets,MatchedAffineIssue

def selected(role,rows):
    if role in ALLOWED[2:]:return list(range(len(rows)))
    df=pd.DataFrame(rows).reset_index();ids=[]
    for (domain,file),g in df.groupby(['domain','file']):
        rates=list(g.groupby('rate')) if 'rate' in g else [(1,g)]
        for rate,subset in rates:
            s=subset.sort_values('origin');n=min(len(s),4//len(rates));ids.extend(s.iloc[np.linspace(0,len(s)-1,n).round().astype(int)]['index'])
    return sorted(ids)

def main():
    device();native=Native();vjp=Sensitivity(native);affine=MatchedAffineIssue(2400,42)
    for role in ALLOWED:
        d=source(role);ids=selected(role,d['rows']);blocks={};meta=[];cost=[]
        for i in range(0,len(ids),6):
            ix=ids[i:i+6];x=d['x'][ix].cuda();bank=d['bank'][ix].cuda();y=d['y'][ix].cuda()
            torch.cuda.synchronize();start=time.perf_counter();a,b,_=vjp.graph(x);torch.cuda.synchronize();ftime=time.perf_counter()-start
            latency=[];adj=vjp.adjoints(a,b,bank,latency)
            with torch.no_grad():
                base=affine.from_fields(x,bank);p,s,obs,gap,anchor=enc(x,bank,base,adj);payload=dict(physics=p,sensitivity=s,**obs,**targets(y,anchor,gap))
            for k,v in payload.items():blocks.setdefault(k,[]).append(v.cpu())
            meta.extend(d['rows'][j] for j in ix);cost.append(dict(role=role,batch=i//6,n=len(ix),forward_ms=ftime*1000,early_vjp_ms=latency[0]*1000,late_vjp_ms=latency[1]*1000))
        out=dict(rows=meta,**{k:torch.cat(v) for k,v in blocks.items()});import pathlib
        path=pathlib.Path(os.getenv('DIPRED_SENS_CACHE','/tmp/dipred-native-vjp-pilot'));path.mkdir(exist_ok=True);dest=path/(role+'.pt');torch.save(out,dest)
        identity=dict(role=role,sha256=sha(dest),windows=len(meta),files=len({(r['domain'],r['file']) for r in meta}),native_checkpoint=sha(CHECKPOINT),rows_sha=hashlib.sha256(json.dumps(meta,sort_keys=True).encode()).hexdigest(),codes={k:sha(HERE/k) for k in ('native_vjp.py','features.py','build.py')},native_code=sha(pathlib.Path(inspect.getfile(type(native.net)))),seven=sha(CONTROLS/(role+'_identity.json')),affine=sha(CONTROLS/'affine_matched_42_2400.pt'),denoiser_example_calls=4*len(meta),vjp_example_calls=2*len(meta))
        (HERE/(role+'_identity.json')).write_text(json.dumps(identity,indent=2)+'\n');pd.DataFrame(cost).to_csv(HERE/(role+'_cost.csv'),index=False);print(role,len(meta),flush=True)
if __name__=='__main__':main()
