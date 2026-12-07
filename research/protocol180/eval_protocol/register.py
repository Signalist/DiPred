"""Partition physical observations into independent, nonoverlapping 200-frame episodes."""
import sys
import numpy as np
import pandas as pd
from ..paths import *

def register():
    reg=load(ROOT/'research/feedback_identification/eval_protocol/manifest.json')
    selected=[]; fingerprints=set()
    for stage,old,count in [('train','train',6),('inner','inner',3),('dev','explore',3),('outer','final',4)]:
        domains=['historical','cylinder','controlled_cylinder']+(['airfoil'] if stage=='outer' else [])
        for dom in domains:
            pool=sorted([r for r in reg['files'] if r['stage']==old and r['domain']==dom],key=lambda r:sha(r['name'].encode()))
            assert len(pool)>=count
            for r in pool[:count]:
                role,name=r['role'],r['name']
                src='output-calibration' if role in ('fit','selection','final') else 'identified-state'
                index=pd.read_csv(ROOT/'research'/src.replace('-','_')/'results/cache-index.csv.gz')
                lookup=dict(zip(index.path,index.iloc[:,-1]))
                base=Path('conditions')/role/name
                clocks=[]
                for k in (0,1):
                    cond=base/(str(k)+'.npz');path=SOURCE/'.cache'/src/cond
                    assert digest(path)==lookup[str(cond)]
                    with np.load(path) as z:
                        h=z['H'].copy();clocks.append(float(z['clock'][0,-1]))
                    fingerprint=sha(h.tobytes())
                    assert fingerprint not in fingerprints;fingerprints.add(fingerprint)
                    label=base/(str(k)+'-label.npy')
                    selected.append(dict(stage=stage,domain=dom,file=name,start=200*k,
                        initial=fingerprint,snapshot=str(cond),snapshot_sha=lookup[str(cond)],
                        velocity=str(label),velocity_sha=lookup[str(label)],archive=src,issue_time=clocks[-1]))
                dt=(clocks[1]-clocks[0])/200
                assert abs(dt-.02)<1e-6
                for row in selected[-2:]:row['dt']=dt
    assert len(set((r['domain'],r['file']) for r in selected))*2==len(selected)
    save(PROTOCOL/'episodes.json',selected)

def prepare(stages):
    for row in load(PROTOCOL/'episodes.json'):
        if row['stage'] not in stages:continue
        folder=CACHE/'observations'/row['initial'];folder.mkdir(parents=True,exist_ok=True)
        parent=SOURCE/'.cache'/row['archive']
        assert digest(parent/row['velocity'])==row['velocity_sha']
        assert digest(parent/row['snapshot'])==row['snapshot_sha']
        with np.load(parent/row['snapshot']) as z:h=z['H'].reshape(1,2,20,32,64)
        assert sha(h.tobytes())==row['initial']
        y=np.load(parent/row['velocity']).reshape(10,2,20,32,64)
        np.save(folder/'initial.npy',h)
        for k,block in enumerate(y[:9]):np.save(folder/f'y{k}.npy',block[None])
        save(folder/'hashes.json',[digest(folder/f'y{k}.npy') for k in range(9)])
if __name__=='__main__':
    if sys.argv[1]=='register':register()
    else:prepare(sys.argv[1:])
