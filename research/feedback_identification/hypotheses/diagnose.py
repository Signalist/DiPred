"""Within-training trajectory test: can the latest observations initialize a low-rank propagator?"""
import json
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'eval_protocol'))
from streams import MANIFEST,issues,truth

def propagate(history,revealed,rank=6):
    support = revealed if revealed is not None else history
    center = support.mean(0)
    x = (support-center).reshape(len(support),-1)
    # Estimate temporal POD using all snapshots on a fixed spatial subsample.
    small = x[:,::4].astype('d')
    vals,u = np.linalg.eigh(small@small.T)
    if vals[-1]<=1e-14:
        return np.broadcast_to(center,(200,)+center.shape)
    keep=np.flatnonzero(vals>vals[-1]*1e-7)[-rank:]
    coordinates=u[:,keep]*np.sqrt(vals[keep])
    operator=np.linalg.lstsq(coordinates[:-1],coordinates[1:],rcond=1e-6)[0]
    radius=max(abs(np.linalg.eigvals(operator)))
    operator/=max(radius,1)
    modes=(u[:,keep].T@x)/np.sqrt(vals[keep])[:,None]
    state=coordinates[-1]
    path=[]
    for _ in range(200):
        state=state@operator
        path.append(state)
    return (center+(np.stack(path)@modes).reshape(200,*center.shape)).astype('f4')

if __name__=='__main__':
    rows=[]
    for domain in sorted({r['domain'] for r in MANIFEST['files'] if r['stage']=='train'}):
        sub=[r for r in MANIFEST['files'] if r['stage']=='train' and r['domain']==domain][:3]
        for row in sub:
            for k,h,prev,ref,_,_ in issues(row,42):
                if prev is None:
                    continue
                proposal=propagate(h,prev)
                y=truth(row,k)
                motion=proposal-proposal.mean(0);target=y-y.mean(0)
                dot=np.mean(motion*target,dtype='d');power=np.mean(motion**2,dtype='d')
                rows.append(dict(file=row['name'],domain=domain,k=k,dot=dot,power=power,
                                 gain=(2*dot-power)/np.mean(target**2)))
    print(json.dumps(rows,indent=2))

