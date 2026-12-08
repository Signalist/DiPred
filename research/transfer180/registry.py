"""Fixed comparison families, model construction and candidate training entry points."""
from .common import *
from .online import Online, extended, meta
from .unroll import Closed, fit

def inherited(arm):
    return dict(family='parent',arm=arm)
def references(task):
    if task=='A':
        names=['native','legacy_simple','simple_open','simple','direct_open','A2-spectral','A3-closed']
        cases={n:inherited(n) for n in names}
        cases.update(simple72=dict(family='extended',kind='simple'),anchor72=dict(family='extended',kind='anchor'))
    else:
        names=['native','legacy_simple','simple','simple_online','patch','prefix_direct','B3-spatial-online']
        cases={n:inherited(n) for n in names}
        for kind in ('simple','patch'):
            for name,lr in [('72',0.),('72_adam',.0001),('72_slow',.00001)]:
                cases[kind+name]=dict(family='extended',kind=kind,lr=lr)
        for kind in ('frozen','cum','last','prefix','window'):
            cases['readout_'+kind]=dict(family='online',kind=kind)
    return cases

def build(task,spec,seed,checkpoint=None):
    family=spec['family']
    if family=='parent':
        return parent_model(task,spec['arm'],seed),parent_route(task,spec['arm'])
    if family=='extended':
        return extended(task,spec['kind'],seed,spec.get('lr',0.)),task=='B'
    if family=='closed':return Closed(seed,checkpoint),True
    if family=='online':
        model=Online(seed,spec['kind'],checkpoint)
        model.patch.net.requires_grad_(False)
        return model,True
    raise ValueError(f'Unknown corrector family {family}')

def train(task,spec,seed,folder):
    if task=='A' and spec['family']=='closed':fit(seed,spec,folder)
    elif task=='B' and spec.get('kind')=='meta':meta(seed,spec,folder)
    else:raise ValueError(spec)
