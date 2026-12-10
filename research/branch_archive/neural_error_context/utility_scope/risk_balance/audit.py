"""Verify group-free, one-trajectory issue on an original wake source example."""
import json
import time
import torch
import pandas as pd
from risk_data import HERE,device,load
from issued import stream
from issue_risk import RiskIssue
from risk_model import field_bank


@torch.inference_mode()
def main():
    device()
    raw,rs=next(iter(stream('source_selection')))
    x,b,v=[raw[k][:1].cuda().contiguous() for k in ('x','b','v')]
    cache=load('source','val')
    assert cache['rows'][0]==rs[0] and torch.equal(x.cpu(),cache['arrays']['x'][:1])
    a=cache['arrays'];records=[];times=[]
    tags=['issued_all_full_erm_42_900','issued_all_full_robust_42_900','issued_all_hist_robust_42_900',
          'clean_shear_flow_full_erm_42_900','clean_shear_flow_full_robust_42_900','clean_shear_flow_hist_robust_42_900']
    for tag in tags:
        m=RiskIssue(tag)
        bank=field_bank(a['h'][:1].cuda(),b,v,a['lib'][:1].cuda(),m.route,m.history)
        standard=m.net(x,bank);common=m.from_fields(x,b,v);live=m(x)
        assert torch.allclose(standard,common,rtol=.002,atol=3e-5)
        assert torch.allclose(standard,live,rtol=.002,atol=3e-5)
        if m.history:
            assert m.native is None and torch.equal(common,m.from_fields(x,-b,-v))
            labels=[]
        else:
            labels=[]
            hook=m.native.native.net.net.register_forward_pre_hook(lambda mod,args:labels.append(int(args[1][0])))
            m(x)
            hook.remove()
            assert labels==[99,66,33,0]
        for rep in range(6):
            for mode,fn in [('head',lambda:m.net(x,bank)),('real_issue',lambda:m(x))]:
                torch.cuda.synchronize();t=time.perf_counter();fn();torch.cuda.synchronize()
                times.append(dict(tag=tag,mode=mode,rep=rep,ms=1000*(time.perf_counter()-t)))
        records.append(dict(tag=tag,source_file=rs[0]['file'],backbone_labels=labels,
                            max_cache_vs_live=(standard-live).abs().max().item(),
                            max_cache_vs_from_fields=(standard-common).abs().max().item()))
    (HERE/'issue_audit.json').write_text(json.dumps(records,indent=2)+'\n')
    pd.DataFrame(times).to_csv(HERE/'timing.csv',index=False)

if __name__=='__main__':
    main()
