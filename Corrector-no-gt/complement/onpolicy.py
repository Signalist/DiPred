"""Re-estimate each closed-loop scalar on its own autonomous histories using frozen predictors."""
import argparse
import json
import numpy as np
import torch
from reliability.backbone import configure
from .data import OUT,WEIGHTS,SEEDS,save
from .references import Native,Reference
from .policy import risk_features
from .forks import fit_scalar,feats,scalar,move,source,direct_stat
MODES=('fixed','lead','state')

@torch.inference_mode()
def train(kind,seed):
    original=json.loads((WEIGHTS/f'fork_{kind}_{seed}.json').read_text())
    rows,H,loader,domain=source(kind,'fit')
    native=Native(kind,seed);reference=Reference(domain)
    models={k:original['closed_'+k] for k in MODES}
    tables={k:[] for k in MODES}
    for i in range(0,len(rows),8):
        part=rows[i:i+8]
        x=loader(part,0,20);y=loader(part,20,H);scale=native.scale(x)
        names=[r['file'] for r in part] if kind==domain else None
        ref=reference.build(x,H,names)
        states={k:x for k in MODES}
        for t in range(0,H,20):
            bbs=native(torch.cat(list(states.values())),scale.repeat(3,1,1,1,1)).chunk(3)
            rr=ref['R'][:,:,t:t+20]
            for k,b in zip(MODES,bbs):
                z=risk_features(ref,states[k],b,rr,t)
                target=direct_stat(b,rr,y[:,:,t:t+20],z,ref['unit'])
                a=torch.cat([feats(z),target],1).cpu().numpy()
                tables[k].extend((row['re'],t,*v) for row,v in zip(part,a))
                states[k]=move(b,rr,scalar(models[k],z,t))
    fitted={k:fit_scalar(np.array(tables[k]),k) for k in MODES}
    save(WEIGHTS/f'onpolicy_{kind}_{seed}.json',fitted)
    save(OUT/f'onpolicy_budget_{kind}_{seed}.json',dict(files=len({r['file'] for r in rows}),prefixes=len(rows),B_calls_per_policy=len(rows)*H//20,
         horizon=H,updates=1,initial='common policy calibration',final='one fit on each scalar policy rollout'))
    print('on-policy',kind,seed,flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('kind');p.add_argument('--seeds',nargs='+',type=int,default=SEEDS);a=p.parse_args();configure()
    for s in a.seeds:train(a.kind,s)
