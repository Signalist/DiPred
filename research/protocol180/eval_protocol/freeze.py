"""Lock selected references and independently measured development denominators."""
import sys
from .baselines import *
from ..paths import *

def prepare_reference(task):
    lock=load(PROTOCOL/(task+'-reference.json'));name=lock['reference']
    cfg=lock['configs'][name];rows=[]
    for seed in SEEDS:
        f=CACHE/'baselines'/task/name/str(seed)
        net=restore(task,cfg,seed,f/'model.pt')
        means=evaluate(task,'dev',name,seed,net,f/'dev',writeback=cfg['writeback'])
        rows.append(means)
    save(PROTOCOL/(task+'-denominator.json'),pd.concat(rows,axis=1).mean(1).to_dict())

def freeze():
    files=sorted(p for p in PROTOCOL.rglob('*') if p.is_file() and p.suffix!='.pyc' and p.name!='freeze.json')
    files+=list(HERE/n for n in ('models.py','train.py','paths.py','session.py','evidence.md'))
    save(PROTOCOL/'freeze.json',{str(p.relative_to(HERE)):digest(p) for p in files})
if __name__=='__main__':
    if sys.argv[1]=='lock':freeze()
    else:prepare_reference(sys.argv[1])
