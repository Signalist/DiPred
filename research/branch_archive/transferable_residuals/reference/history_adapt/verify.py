"""Prediction API equivalence and conditional variance stability on real source examples."""
import json
import torch
from history import ROOT,features,experts
from modal import modal_bank,modal_features
from kriging import context,estimate,solve
from fit_state import load_split,device
from infer import restore
@torch.inference_mode()
def main():
    device();x=load_split('source_selection')['x'][[0,-1]].cuda()
    out={}
    old,r1,k=features(x),modal_features(x),context(x)
    for name in ('direct','backtest','no_backtest','no_ols','backtest_modal','no_backtest_modal','kernel_calibrated','kernel_shared','kernel_analytic','kernel_ignore_backtest'):
        m=restore(name)
        if name.startswith('kernel_'):expect=m.from_cache(x,k)
        elif name.endswith('_modal'):expect=m.from_features(r1)
        else:expect=m.from_features(old)
        diff=float((expect-m(x)).abs().max());assert diff<1e-6,(name,diff)
        out[name]=diff
    for fn in (modal_bank,lambda x:solve(x,estimate(x)[0],20)):
        name=fn.__name__;base=fn(x);affine=fn(x*1.4+.11)
        diff=(affine-base*1.4-.11).abs()
        out[name+'_affine_mean']=float(diff.mean())
        out[name+'_affine_max']=float(diff.max())
        assert diff.mean()<2e-6
    (ROOT/'verify.json').write_text(json.dumps(out,indent=2)+'\n')
if __name__=='__main__':main()
