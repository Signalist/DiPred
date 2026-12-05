"""Replay deployed prediction and matched numerical controls on a real previously registered file."""
import json
import time
import numpy as np
import pandas as pd
import torch
from direction_coordinates import representation,unpatch,patch,choose_basis,Coefficients
from issue_risk import GlobalRisk,inputs
from issue_prefix import PrefixIssue
from external_data import CACHE,ROOT
from fit_state import device
from common import legal
from state_data import file_hash

def main():
    device()
    r=json.loads((ROOT/'settings_cache.json').read_text())['records'][0]
    path=CACHE/'settings'/r['cache'];assert file_hash(path)==r['sha256']
    d=torch.load(path,map_location='cuda')
    methods={a:PrefixIssue(a) for a in ('strong','history','ortho','global')}
    x,y=d['x'],d['y']
    history=methods['history'].history
    result={'file':r['file'],'sha256':r['sha256'],'calls':{},'params':{'history':sum(p.numel() for p in history.parameters())}}
    with torch.inference_mode():
        z=legal(x,d['b'],d['v']);gl=methods['global'].model
        q=d['v']+gl.center.location(z,gl.scale.scale(z))
        f,h,raw,o,unit=representation(history,x,q)
        assert torch.equal(x,unpatch(patch(x[:,:,None]).squeeze(-2)))
        e=patch((y-h)[:,:,None]).squeeze(-2);reg=methods['ortho'].model.networks['ortho',42]
        c=reg(f,unit);basis=choose_basis('ortho',raw,o)
        pred=h+unpatch((c[...,None]*basis).sum(-2))
        g=(basis@basis.transpose(-2,-1))/64
        estimated=e.square().mean()-2*((basis*e[...,None,:]).mean(-1)*c).sum(-1).mean()+((c[...,None,:]@g@c[...,None]).mean())
        assert torch.allclose(estimated,(pred-y).square().mean(),rtol=1e-5)
        result['abs_gram_mse_error']=float((estimated-(pred-y).square().mean()).abs())
        base,fields,_=inputs(history,x,q);swapped,sfields,_=inputs(history,x,q.flip(2)+.17)
        head=GlobalRisk('x_only').cuda();head.load_state_dict(torch.load(ROOT/'issue_risk_x_only_42.pt')['weights'])
        delta=(head.issue(base,fields)-head.issue(swapped,sfields)).abs().max().item()
        result['x_only_change_under_q_replacement']=delta;assert delta<1e-7
        masked=Coefficients('no_risk').cuda();masked.load_state_dict(torch.load(ROOT/'direction_no_risk_42.pt')['weights'])
        different=f.clone();different[...,6]=1.7;different[...,10:14]=-3.2
        no_risk=(masked(different,10*unit)-masked(f,unit)).abs().max().item()
        assert no_risk==0
        result['direction_masked_risk_invariance']=no_risk
        predicted=gl.from_reference(x,q)[0]['full_42']
        expected={'ortho':pred,'global':predicted,'strong':d['v'],'history':h}
        result['params']['global_head']=sum(p.numel() for p in gl.nets['full',42].parameters())
        result['params']['ortho_head']=sum(p.numel() for p in reg.parameters())
        for name,model in methods.items():
            counted=[]
            hook=model.direct.native.net.net.register_forward_hook(lambda *unused:counted.append(1))
            one=model.predict(x[:1])
            hook.remove()
            assert len(counted)==4
            many=model.predict(x)
            assert torch.allclose(expected[name],many,rtol=1e-5,atol=1e-6),(name,(expected[name]-many).abs().max())
            diff=float((one-expected[name][:1]).square().mean());assert diff<1e-8
            result['calls'][name]=dict(single_denoise=len(counted),batch2_max_abs=float((many-expected[name]).abs().max()),single_vs_cached_batch_mse=diff)
        timings=[]
        rng=np.random.default_rng(771)
        for k in range(23):
            for name in rng.permutation(list(methods)):
                torch.cuda.synchronize();start=time.perf_counter()
                methods[name].predict(x[:1]);torch.cuda.synchronize()
                if k>=3:timings.append(dict(arm=name,repeat=k-3,ms=1000*(time.perf_counter()-start)))
    df=pd.DataFrame(timings);df.to_csv(ROOT/'prefix_end_to_end_timings.csv',index=False)
    result['median_ms']=df.groupby('arm').ms.median().to_dict()
    result['timing_scope']='Same shared GPU session, batch 1, loaded models, three warm-ups, twenty interleaved timed repeats. History entry deliberately includes the frozen execution to match project budget; historical readout itself is X-only.'
    (ROOT/'prefix_issue_check.json').write_text(json.dumps(result,indent=2)+'\n')

if __name__=='__main__':main()
