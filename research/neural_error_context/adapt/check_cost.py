"""Real-window API equality, per-example reset, and interleaved warm incremental timing."""
import json,time
from unittest.mock import patch
import numpy as np
import pandas as pd
import torch
from adapt_model import ROOT,Context,simple
from adapt_score import data,Biv
from adapt_issue import restore_adapt
from credit import local_credit
from anchor_probe import discrepancy
from fit_state import device
@torch.inference_mode()
def main():
    device();_,d=next(data('source_selection'));x,b,v=[d[k][:2] for k in ('x','b','v')]
    ctx=Context();q=Biv()(x,b,v);prep=ctx.prepare(x)
    cand=[('adapt',''),('process',''),('process','_biv'),('process','_biv_long'),('credit','_biv'),('radius','_biv')]
    if (ROOT/'a_process_42_biv_natural.pt').exists():cand.append(('process','_biv_natural'))
    results={};lat=[]
    for nm,tag in cand:
        net=restore_adapt(nm,42,tag);q0=q if '_biv' in tag else v
        p=ctx.packed(x,q0 if tag.endswith(('_hide','_natural')) else b,q0,prep)
        if nm=='credit':p.append(local_credit(ctx.motion,x))
        if nm=='radius':p.append(discrepancy(ctx,x))
        instance=net.model if hasattr(net,'model') else net.net
        canonical=instance(p)[0]
        observed=[]
        old=torch.linalg.solve
        def inspect(a,bb):
            zz=old(a,bb)
            if a.ndim==6 and a.shape[-2:]==(20,20):
                with torch.autocast('cuda',enabled=False):observed.append(float((a.double()@zz.double()-bb.double()).abs().max()/bb.double().abs().max().clamp_min(1e-8)))
            return zz
        with patch('torch.linalg.solve',inspect):
            pred=net(x,b,v)
        individual=torch.cat([net(xx,bbb,vv) for xx,bbb,vv in zip(x.split(1),b.split(1),v.split(1))])
        back=net(x,b,v.flip(0))
        results[nm+tag]=dict(cached_max=float((pred-canonical).abs().max()),reset_max=float((pred-individual).abs().max()),
            solve_relative_max=max(observed) if observed else None,changed_q_rms=float((pred-back).square().mean().sqrt()),trainable_head=sum(a.numel() for a in instance.parameters()))
        assert results[nm+tag]['cached_max']<1e-5 and results[nm+tag]['reset_max']<6e-5,(nm,results[nm+tag])
        if observed:print('normal equations',nm+tag,observed,flush=True)
        if observed:assert max(observed)<2e-4,(nm,observed)
    nets={nm+tag:restore_adapt(nm,42,tag) for nm,tag in cand}
    nets['history_only']=lambda x,b,v:ctx.history(x)
    nets['empirical_only']=lambda x,b,v:ctx.prepare(x)[5]
    # Time empirical without computing the frozen CNN or the independent neural-motion probes.
    from history import features,risk_logits
    def empirical(x,b,v):
        h,s,m,paths,r=features(x);return m+s[:,:,None]*(risk_logits(r).softmax(2)*paths).sum(2)
    nets['empirical_only']=empirical
    nets['simple_regression']=lambda x,b,v:simple(ctx.packed(x,b,v))[0]
    rng=np.random.default_rng(639)
    for j in range(25):
        i=j%2
        for name in rng.permutation(list(nets)):
            torch.cuda.synchronize();start=time.perf_counter();nets[name](x[i:i+1],b[i:i+1],v[i:i+1]);torch.cuda.synchronize()
            if j>=4:lat.append(dict(rep=j-4,arm=name,ms=(time.perf_counter()-start)*1000))
    df=pd.DataFrame(lat);df.to_csv(ROOT/'timings.csv',index=False)
    (ROOT/'api_check.json').write_text(json.dumps(results,indent=2)+'\n')
    print(df.groupby('arm').ms.median().to_string(),flush=True);print(results,flush=True)
if __name__=='__main__':main()
