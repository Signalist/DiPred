import argparse,json
import torch
from combine_data import ROOT,source,device,NAMES
from combine_model import CombinationSuite
from multi_combine import MultiSuite
from extended_score import Extended
from fast_issue import FastCombination
from history import restore_history
@torch.inference_mode()
def check(tag):
    device();x,b,v,*_=source('source_selection');x,b,v=(t[:2].cuda() for t in (x,b,v))
    full=FastCombination(tag);a=full(x,b,v)
    small=(CombinationSuite() if tag=='matched' else MultiSuite()).predict(x,b,v)
    _,more=Extended(tag).predict(x,b,v)
    small.update(more);small['H_no_support']=restore_history('no_backtest',42)(x)
    dev={k:float((v-a[k]).abs().max()) for k,v in small.items() if k in a}
    assert max(dev.values())<2e-7,dev
    assert all(v.shape==x.shape and v.isfinite().all() for v in a.values())
    (ROOT/f'fast_{tag}_checks.json').write_text(json.dumps({'standalone_source_max':dev,'returned':list(a)},indent=2)+'\n')
    print(tag,len(a),max(dev.values()),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('tag',choices=['matched','multi']);check(p.parse_args().tag)
