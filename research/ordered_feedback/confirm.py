import sys
from .register import HERE, RESULT, read, sha, SEEDS
from .base import Bases
from .measure import dataset
from .train import checkpoint,load_head,score
from .head import ARMS
from .tape import tape,Refreshed

def main(roles):
    lock=read(HERE/'candidate-lock.json')
    assert all(sha((HERE/p).read_bytes())==v for p,v in lock['code'].items())
    provider=Bases()
    for role in roles:
        data,rows=dataset(role)
        for proto,method in lock['references'].items():
            src=provider if proto=='A' else Refreshed(data,tape(provider,role,proto,method,data,rows))
            for seed in SEEDS:
                for arm in ARMS[proto[0]]:
                    name=f'{proto}-{arm}-{seed}'
                    assert sha(checkpoint(proto,arm,seed).read_bytes())==lock['checkpoints'][name]
                    if (RESULT/role/(name+'-cost.json')).exists():continue
                    score(src,proto,method,data,rows,arm,seed,load_head(proto,arm,seed),role)
                    print(role,name,flush=True)
if __name__=='__main__':main(sys.argv[1:] or ['locked12','historical22'])
