"""One locked panel with all methods and controls; completed cells are immutable."""
import sys
from .score import *
from .deploy_lock import verify
def run(task):
    verify();check_frozen();lock=load(HERE/'protocol/deploy.json')[task];seal=digest(HERE/'protocol/deploy.json')
    for name,row in lock['arms'].items():
        for seed in SEEDS:
            folder=CACHE/'outer'/task/name/str(seed)
            if (folder/'complete.json').exists():
                assert load(folder/'complete.json')['seal']==seal
                continue
            ck=None
            if row.get('checkpoints'):
                entry=row['checkpoints'][str(seed)];ck=HERE/entry['path'];assert digest(ck)==entry['sha']
            if row['spec']['family']=='separate':
                from .separate import evaluate_heads
                result=evaluate_heads('outer',name,row['spec'],seed,folder,ck)
            else:result=evaluate_one(task,'outer',name,row['spec'],seed,folder,ck)
            save(folder/'complete.json',dict(seal=seal,result=result))
        print(task,name,flush=True)
if __name__=='__main__':run(sys.argv[1])
