"""Analytic gradient, equal-risk limit, actual paired data and isolation checks."""
import json
import torch
from risk_data import HERE,FAMILIES,HOLDS
from risk_train import tags


def main():
    r=torch.tensor([-.42,-.05,.18,.53],dtype=torch.float64,requires_grad=True)
    objective=.20*r.mean()+.80*(torch.logsumexp(4*r,dim=0)-torch.log(torch.tensor(float(len(r)),dtype=r.dtype)))/4
    deriv=torch.autograd.grad(objective,r)[0]
    w=.20/len(r)+.80*torch.softmax(4*r.detach(),dim=0)
    err=(w-deriv).abs().max().item()
    assert err<1e-12
    weight0=.20/7+.80*torch.zeros(7,dtype=torch.float64).softmax(0)
    assert (weight0-1/7).abs().max()<1e-12 and abs(w.sum()-1)<1e-12
    folds={}
    for name in ['clean_'+h+'_reference.json' for h in HOLDS]+['clean_all_reference.json','issued_all_reference.json']:
        p=HERE/name
        if not p.exists():continue
        rec=json.loads(p.read_text())
        assert rec['active']==[g for g in FAMILIES if g!=rec['fold']]
        if rec['fold']!='all':
            assert all(rec['fold'] not in f for f in rec['source'])
        assert abs(sum(rec['history_coefficients'])-1)<1e-6
        folds[name]=dict(active=rec['active'],group_scales_positive=min(rec['units'].values())>0)
    (HERE/'objective_audit.json').write_text(json.dumps(dict(smoothmax_gradient_max=err,
       initial_weight_max_error=(weight0-1/7).abs().max().item(),families=folds),indent=2)+'\n')


if __name__=='__main__':
    main()
