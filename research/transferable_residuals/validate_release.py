"""Check field identities, paired data lineage, full lead counts, checkpoint hashes and plot dimensions."""
import hashlib
import json
from collections import Counter
from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image
from external_data import CACHE,ROOT

def sha(f):
    h=hashlib.sha256()
    with open(f,'rb') as s:
        for b in iter(lambda:s.read(1<<19),b''):h.update(b)
    return h.hexdigest()

def main():
    lock=json.loads((ROOT/'freeze_paired.json').read_text());track=json.loads((ROOT/'paired_cache.json').read_text())
    assert sha(ROOT/'freeze_paired.json')==track['freeze']
    for group in ['code','weights']:
        for f,v in lock[group].items():assert sha(ROOT/f)==v,f
    assert sha(ROOT/'paired_reservation.json')==lock['reservation_sha256']
    previous=set()
    old_hash=set()
    for ph in ('confirm','reserve','foil','settings'):
        for r in json.loads((ROOT/f'{ph}_cache.json').read_text())['records']:
            previous.add((r['domain'],r['file']));old_hash.add(r['x_sha256'])
    xhash={};yhash={};records=track['records'];assert len(records)==len({(r['domain'],r['file']) for r in records})
    for r in records:
        dom=r['domain'];mode,geom=dom.split('_',1)
        if mode=='real':assert (geom,r['file']) not in previous
        assert sha(CACHE/'paired'/r['cache'])==r['sha256']
        assert r['denoising_evaluations']==4*len(r['origins']) and len(set(r['origins']))==len(r['origins'])
        xhash.setdefault(r['x_sha256'],[]).append([dom,r['file']]);yhash.setdefault(r['y_sha256'],[]).append([dom,r['file']])
    tables={};images=[]
    for ph in ('settings','paired'):
        for m in ('registered','direction','global','path'):
            df=pd.read_csv(ROOT/f'{ph}_{m}_leads.csv.gz');keys=['split','file','origin','arm']
            assert np.isfinite(df[['mse','dynamic','mean_field','lag1','lag4']].to_numpy()).all()
            ng=df.groupby(keys)
            assert ng.size().eq(20).all() and ng.lead.nunique().eq(20).all() and df.lead.between(1,20).all()
            tables[f'{ph}_{m}']=len(df)
        for f in sorted([*ROOT.glob(f'{ph}_*_mechanism_*.png'),*ROOT.glob(f'{ph}_*_content_unique_*.png')]):
            with Image.open(f) as pic:width,height=pic.size
            assert width*2==height*5
            images.append(dict(path=f.name,size=[width,height]))
    result=dict(previous_file_count=len(previous),records=len(records),modalities=dict(Counter(r['domain'] for r in records)),total_origins=sum(len(r['origins']) for r in records),total_single_trajectory_denoising_evaluations=sum(r['denoising_evaluations'] for r in records),weight_hash_count=len(lock['weights']),code_hash_count=len(lock['code']),duplicate_batched_X=[v for v in xhash.values() if len(v)>1],duplicate_batched_Y=[v for v in yhash.values() if len(v)>1],X_hash_overlap_with_previous=list(old_hash.intersection(xhash)),tables=tables,plots=images,private_cache='Local-only velocity arrays omitted. Unique file hashes do not establish independence of pretraining or measurement instruments.')
    (ROOT/'paired_validation.json').write_text(json.dumps(result,indent=2)+'\n')
    print({k:result[k] for k in ('records','total_origins','duplicate_batched_X','duplicate_batched_Y','X_hash_overlap_with_previous')})

if __name__=='__main__':main()
