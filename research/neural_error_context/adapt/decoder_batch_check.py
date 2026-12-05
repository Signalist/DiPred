"""Quantify shared-anchor GPU batch arithmetic separately from raw/packed feature parity."""
import json
import torch,numpy as np
from decoder_eval import DecoderIssue
from decoder_probe import ROOT,prep,get,contrast
from fit_state import device,load_split

@torch.inference_mode()
def audit():
    device();d=prep('source_selection');raw=load_split('source_selection');out={}
    for arm in ('x_only','x_internal','q_internal'):
        issue=DecoderIssue(arm);by={}
        for count in (1,2,5):
            ids=np.arange(count);f=raw['f'][:count].cuda();x,b,v,q,s,c=get(d,ids,ids)
            s0=issue.history(x,b,v);q0=s0 if arm.startswith('x_') else issue.ref(x,b,v)
            feat=contrast(f).half().float()
            full=issue(x,b,v,f);stored=issue.net(x,b,v,q,s,c);fresh=issue.net(x,b,v,q0,s0,feat)
            local=float((fresh-full).abs().max());assert local<1e-7,(arm,count,local)
            if count==5:assert torch.allclose(stored,full,atol=1.5e-7,rtol=2e-6),(arm,count,float((stored-full).abs().max()))
            by[count]=dict(cache_max=float((stored-full).abs().max()),cache_rms=float((stored-full).square().mean().sqrt()),S_max=float((s0-s).abs().max()),q_max=float((q0-q).abs().max()) if not arm.startswith('x_') else None,raw_f_equivalence_max=float((feat-c).abs().max()),head_max=local)
        out[arm]=by
    (ROOT/'decoder_batch_check.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out))
if __name__=='__main__':audit()
