"""Exact-frame crosscheck of the previously opened v5 panels against earlier corrected-field records."""
from collections import defaultdict
import hashlib,os
import numpy as np
import pandas as pd
import torch
from dataset_v5 import pathset
from history_join import OLD,ROOT,GEOS,canon,history
def digest(frame):return hashlib.sha256(np.ascontiguousarray(frame).tobytes()).digest()
def tokens(a):
    left=np.ascontiguousarray(a[0,:,13,22]).view(np.uint32).astype(np.uint64)
    right=np.ascontiguousarray(a[1,:,17,31]).view(np.uint32).astype(np.uint64)
    return (left<<np.uint64(32))|right
def run():
    index=defaultdict(lambda:defaultdict(set))
    for ph in ('confirmation','replication'):
        for p,r,_ in pathset(ph):
            d=torch.load(p,map_location='cpu');g=(ph,r['domain'],r['file'])
            for x,y in zip(d['x'],d['y']):
                v=torch.cat((x,y),1).numpy()
                for k,frame in zip(tokens(v),v.transpose(1,0,2,3)):index[int(k)][digest(frame)].add(g)
    universe=np.array(sorted(index),dtype='uint64')
    base=OLD/'.cache';pool=defaultdict(list);hist,_=history()
    for p in (base/'complement').glob('*/*/*.npy'):
        g,m=p.parts[-3:-1];pool[m,g,canon(p.stem+'.h5')].append(p)
    for p in (base/'conditional-rollout').glob('*/*_[xy].npy'):
        g=p.parent.name;pool['real',g,canon(p.stem.rsplit('_',2)[0]+'.h5')].append(p)
    for p in (base/'long-piv/confirm').glob('*/*-[xy].npy'):
        g=p.parent.name
        if g not in GEOS:continue
        pool['real',g,canon(p.stem.rsplit('-',2)[0]+'.h5')].append(p)
    counted=[];match=[]
    for old,paths in sorted(pool.items()):
        if not hist[old].get('corrector_score') and not hist[old].get('corrector_fit'):continue
        hits=defaultdict(set);nn=0
        for p in paths:
            a=np.load(p,mmap_mode='r')
            if a.ndim!=4 or a.shape[0]!=2 or a.shape[2:]!=(32,64):continue
            keys=tokens(a);ii=np.searchsorted(universe,keys);ii=ii.clip(max=len(universe)-1)
            for j in np.where(universe[ii]==keys)[0]:
                h=digest(a[:,j]);kk=int(keys[j])
                for k in index[kk].get(h,[]):hits[k].add(h)
            nn+=len(keys)
        counted.append(dict(old_modality=old[0],old_geometry=old[1],canonical=old[2],cache_arrays=len(paths),frames_checked=nn))
        for k,vs in hits.items():
            if len(vs)>=5:match.append(dict(phase=k[0],domain=k[1],file=k[2],old_modality=old[0],old_geometry=old[1],old_canonical=old[2],same_typed=(old[0]+'_'+old[1],old[2])==(k[1],canon(k[2])),identical_distinct_frames=len(vs),old_corrector_score=' | '.join(hist[old].get('corrector_score',[])),old_corrector_fit=' | '.join(hist[old].get('corrector_fit',[]))))
    pd.DataFrame(counted).to_csv(ROOT/'v5_older_cache_coverage.csv',index=False);tab=pd.DataFrame(match);tab.to_csv(ROOT/'v5_older_content_matches.csv',index=False)
    print(len(counted),sum(r['frames_checked'] for r in counted),len(match),flush=True)
    if len(tab):print(tab.groupby(['phase','same_typed']).size());print(tab[~tab.same_typed].to_string(index=False))
if __name__=='__main__':run()
