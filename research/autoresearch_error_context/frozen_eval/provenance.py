"""Hash every replayed checkpoint and imported project source using one observed validation prefix."""
import os
import sys
from pathlib import Path
import torch
from registry import DEPS,ROOT,read,save,sha,V5
from release import Endpoints

def manifest():
    d=read(ROOT/'frozen_eval/splits.json')['validation'][0]
    x=torch.load(d['path'],map_location='cpu')['x'][d['indices'][:1]].cuda()
    weights=set()
    original=torch.load
    def track(path,*args,**kwargs):
        if isinstance(path,(str,Path)):weights.add(Path(path).resolve())
        return original(path,*args,**kwargs)
    torch.load=track
    with torch.inference_mode():
        m=Endpoints()
        p=m.full(x,*m.bv(x))
        m.support(x)
        m.only_history(x)
        m.wide(x,p,909)
        m.native_members(x,910)
    torch.load=original
    base=Path(os.environ['DIPRED_TS_ROOT'])
    files={Path(getattr(k,'__file__','') or '').resolve() for k in sys.modules.values()}
    sources={str(p.relative_to(base)):sha(p) for p in files if base in p.parents and p.is_file() and ROOT not in p.parents}
    weights.update([V5/'combination/multi/combine_fforma6.json', DEPS/'residual_state_20x20/results/cache.json'])
    return dict(sources=sources,weights={str(p.resolve().relative_to(base)):sha(p) for p in weights},
        torch=torch.__version__,python=sys.version,gpu=torch.cuda.get_device_name(0),cuda=torch.version.cuda,
        roles=dict(backbone='pretraining member list unverified',direct='original fit, source-selected',simple_refit='original fit, source-selected, simple_fit_42_best',
        historical='released original and mixed measured/numerical training, some selected on source validation',
        ridge='expanded, including older simulation development and other PDE sources; see reverse_observer/expanded_ledger.json',
        risk='original field scale trained on source; new residual laws only fit the registered fit split',
        new='new coefficients see fit only; outer conditions are head-level holdouts'),
        sampler=[99,66,33,0],normalization='original release statistics for native and direct, per-window physical scales for new heads')
if __name__=='__main__':save(ROOT/'baseline_manifest.json',manifest())
