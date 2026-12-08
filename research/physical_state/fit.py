"""Source-only pretraining and closed-form fits. Fit and score are separate entry points."""
import hashlib
import json
import time
import torch
from .data import Bases, HERE, OUT, read_cases, common_tape, common_windows
from .model import ARMS, PERM, Moments, design, library


def fit_operators(uv,tape,protocol):
    moments = {k: Moments() for k in ('physical','residual','scrambled')}
    for i,j,h,r,b,p,y in common_windows(uv,tape,protocol):
        for name,seq in [('physical',y),('residual',y-b),('scrambled',y[:,:,PERM])]:
            s = seq[:,:,:-1]
            z = library(s)[:,:,:,j%2::2,(i+j)%2::2].movedim(1,-1).flatten(0,-2)
            target = (seq[:,:,1:]-s)[:,:,:,j%2::2,(i+j)%2::2].movedim(1,-1).flatten(0,-2)
            moments[name].add(z,target)
    return {k:m.solve() for k,m in moments.items()}


def fit_readouts(uv,tape,protocol,ops):
    output = {}
    for anchor in ('native','strong'):
        for arm in ARMS:
            stats = [[Moments() for lead in range(4)] for channel in range(2)]
            for i,j,h,r,b,p,y in common_windows(uv,tape,protocol):
                ref = b if anchor=='native' else p
                z = design(arm,h,r,b,ref,ops)[:,:,:,j%2::2,(i+j)%2::2]
                delta = (y-ref)[:,:,:,j%2::2,(i+j)%2::2]
                for c in range(2):
                    for g in range(4):
                        sl = slice(5*g,5*g+5)
                        stats[c][g].add(z[:,c,sl].reshape(-1,z.shape[-1]),delta[:,c,sl].reshape(-1,1))
            output[anchor,arm] = torch.stack([torch.stack([s.solve()[:,0] for s in row]) for row in stats])
    return output


def load_weights(protocol):
    path = OUT / f'weights-{protocol}.json'
    doc = json.loads(path.read_text())
    ops = {k:torch.tensor(v,device='cuda') for k,v in doc['operators'].items()}
    heads = {tuple(k.split('/')):torch.tensor(v,device='cuda') for k,v in doc['heads'].items()}
    return ops, heads


def main():
    base = Bases()
    uv,rows = read_cases('fit')
    OUT.mkdir(exist_ok=True)
    for proto in ('A','B'):
        start = time.monotonic()
        pair = common_tape(base,'fit',proto,uv,rows)
        ops = fit_operators(uv,pair,proto)
        heads = fit_readouts(uv,pair,proto,ops)
        doc = dict(operators={k:v.tolist() for k,v in ops.items()},
                   heads={'/'.join(k):v.tolist() for k,v in heads.items()})
        path = OUT / f'weights-{proto}.json'
        path.write_text(json.dumps(doc,indent=1)+'\n')
        print(proto,len(rows),'files',round(time.monotonic()-start,1),'seconds',flush=True)
    names = ('model.py','fit.py','protocol.json','results/weights-A.json','results/weights-B.json')
    (OUT/'fit-lock.json').write_text(json.dumps({p:hashlib.sha256((HERE/p).read_bytes()).hexdigest() for p in names},indent=2)+'\n')

if __name__=='__main__':
    main()

