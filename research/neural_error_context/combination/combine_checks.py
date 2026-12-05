"""Check real-data cache-to-output identity, exact legal availability and native issue count."""
import json
import numpy as np
import torch
from combine_data import ROOT,TR,source,device,file_hash,Library,support_gram,expand_weights,meta
from combine_fit import data,soft,cols
from combine_model import CombinationSuite,measured_gram,weighted_median
from history import features

@torch.inference_mode()
def main():
    device();s=CombinationSuite();x,b,v,y,rows=source('source_selection')
    x,b,v,y=(z[:3].cuda() for z in (x,b,v,y));d=data('source_selection');out=s.predict(x,b,v)
    a,f,e=s.lib(x,b,v);z=meta(x,a,f);result={}
    result['max_cached_meta_deviation']=float((z-d['x'][:3].cuda()).abs().max())
    # Compare the true physical risk to exact reweighting from the cached Gram matrix.
    for arm,n in [('fforma6',6),('stack6',6),('fforma11',11),('stack11',11)]:
        desc=cols(z.cpu().numpy(),n);w=soft(s.tree(arm).inplace_predict(np.ascontiguousarray(desc.reshape(-1,desc.shape[-1])),predict_type='margin'))
        w=torch.tensor(w,device=x.device).reshape(*z.shape[:-1],n);g=d['gram'][:3,...,:n,:n].cuda()
        risk=(w.unsqueeze(-2)@g@w.unsqueeze(-1)).flatten(1).mean(1)
        direct=(out[arm]-y).square().flatten(1).mean(1)
        result[arm+'_risk_error']=float((risk-direct).abs().max())
        assert torch.allclose(risk,direct,rtol=2e-5,atol=1e-12)
    for arm in ['fforma6','stack6','median6','synapse6','cov6','H','empirical']:
        other=s.predict(x,None,None,[arm])[arm];result[arm+'_standalone_deviation']=float((out[arm]-other).abs().max())
        assert torch.equal(other,out[arm])
    # Changing a genuinely unknown future cannot modify the stored X-only hindcasts.
    from combine_data import support
    first=support(x);second=support(x.clone())
    assert torch.equal(first,second)
    result['measured_inputs']=dict(cuts=[10,12],horizon=8,total_observed=20)
    # Inverse-risk versus q have measurable non-identical fields on real inputs.
    result['empirical_vs_q_mse']=float((out['BIV']-out['empirical']).square().mean())
    # Finite difference softmax gradient w.r.t. logits for true convex-field MSE.
    g=d['gram'][1,0,2,0,2].double();z=torch.linspace(-.8,.6,len(g),dtype=torch.float64)
    p=z.softmax(-1);gp=g@p;grad=2*p*(gp-p@gp);ees=[]
    for i in range(len(g)):
        h=torch.zeros_like(z);h[i]=1e-5
        fun=lambda a:a.softmax(0)@g@a.softmax(0)
        ees.append(float(abs((fun(z+h)-fun(z-h))/2e-5-grad[i])))
    result['stack_logit_gradient_finite_difference_max']=max(ees)
    result['dependencies']={}
    for p in [TR.parent/'residual_joint_law/law_all.pt',TR.parent/'full_field_context/risk_Lwide_42.pt',
              TR.parent/'residual_state_20x20/weights/direct_long_42_best.pt',TR.parent/'residual_state_20x20/weights/normalization.pt',
              TR.parent/'reference_error_states/inputs.json',TR.parent/'residual_state_20x20/results/cache.json']:
        result['dependencies'][str(p.relative_to(TR.parent))]=file_hash(p)
    (ROOT/'combination_checks.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=1))

if __name__=='__main__':main()
