"""Model inventory. All decisions are fixed before opening confirmation labels."""
from .anchor import Anchor,MODES
from .estimator import Estimator,Legacy
from .common import *
from research.transfer180.online import extended
A_MASK=('zero','mean','last','anomaly','shuffle','global','edge','interior')
A_FIT=MODES+('global','edge','interior')
A_BASE=['native','simple72','anchor72','direct_open','A2-spectral']
B_SOLVE=['frozen','last','cum','prefix','window','exact','prefix_half','prefix_two','prefix_warm','repeat2','last_exact','duplicate_exact']
B_LEARN=['prior_support','prior_next','basis_support','basis_next','basis_direct','basis_next_frozen']
B_BASE=['native','simple72','patch72','B3_frozen','B3_original','B3_seq','B3parent_frozen','B3parent_cum','shared_frozen','shared_cum']
def names(task):
    if task=='A':return A_BASE+['fit_'+m for m in A_FIT]+['mask_'+m for m in A_MASK]+['state_current','state_mean','state_order','state_mean_direct','state_order_direct']
    return B_BASE+[('readout_cum' if n=='cum' else n) for n in B_SOLVE]+B_LEARN
def fit_name(task,name):
    if task=='A':return name if name.startswith(('fit_','state_')) else None
    if name.startswith(('B3parent_','shared_')):return name.split('_')[0]
    if name in B_LEARN:return name.replace('_frozen','')
def checkpoint(task,name,seed):
    key=fit_name(task,name)
    if key is None:return None
    f=parameters(task,key,seed)
    if not (f/'model.pt').exists():f=RESULTS/'weights'/task/key/str(seed)
    assert digest(f/'model.pt')==load(f/'fit.json')['weight']
    return f/'model.pt'
def build(task,name,seed,ck=None):
    if name not in names(task):raise ValueError((task,name))
    if name=='native':return parent_model(task,'native',seed)
    if name=='simple72':return extended(task,'simple',seed)
    if task=='A':
        if name=='anchor72':return extended('A','anchor',seed)
        if name.startswith('mask_'):return Anchor(seed,name[5:],old=True)
        if name.startswith('fit_'):return Anchor(seed,name[4:],ck or checkpoint(task,name,seed))
        if name.startswith('state_'):
            from .initial import State
            return State(seed,name[6:],ck or checkpoint(task,name,seed))
        return parent_model('A',name,seed)
    if name=='patch72':return extended('B','patch',seed)
    if name.startswith('B3_'):return Legacy(seed,name[3:])
    if name.startswith(('shared_','B3parent_')):
        family,mode=name.split('_')
        return Estimator(seed,mode,parent='B3' if family=='B3parent' else 'patch',shared=family=='shared',weights=ck or checkpoint(task,name,seed))
    if name in B_LEARN:
        mode='frozen' if name in ('basis_direct','basis_next_frozen') else 'cum'
        return Estimator(seed,mode,weights=ck or checkpoint(task,name,seed))
    return Estimator(seed,'cum' if name=='readout_cum' else name)
