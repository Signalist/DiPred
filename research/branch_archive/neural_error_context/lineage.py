"""Identify reused velocity fields even when cadence or filename changes. No scores enter the filter."""
import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path
import pandas as pd
import torch
from state_data import CACHE as SOURCE,OUT,file_hash
from transfer import CACHE as LEGACY,ROOT as LEGACY_ROOT
from dataset_v5 import ROOT,LOCAL,V4,OLD_CACHE,OLD_PHASES,pathset

def sha(a):
    return hashlib.sha256(a.contiguous().numpy().tobytes()).digest()

def frameids(x,y):
    seq=torch.cat((x,y),1).transpose(0,1).contiguous()
    return {sha(a) for a in seq}

def old_paths():
    for role in ('fit','source_selection','development','historical'):
        raw=torch.load(SOURCE/(role+'.pt'),map_location='cpu');parts=defaultdict(set)
        for x,y,r in zip(raw['x'],raw['y'],raw['rows']):parts[r['file']].update(frameids(x,y))
        del raw
        for name,frames in parts.items():yield ('source/'+role,'source',name),frames
    for role in ('legacy',*OLD_PHASES):
        if role=='legacy':
            rec=json.loads((LEGACY_ROOT/'transfer_cache.json').read_text())['rows']
            items=[(LEGACY/r['cache'],r,role) for r in rec]
        else:items=pathset(role)
        for file,r,_ in items:
            a=torch.load(file,map_location='cpu')
            yield (role,r['domain'],r['file']),set().union(*(frameids(x,y) for x,y in zip(a['x'],a['y'])))

def base_index():
    folder=LOCAL/'checked';folder.mkdir(parents=True,exist_ok=True);dst=folder/'old-index.pt'
    key=file_hash(Path(__file__))
    if dst.exists():
        data=torch.load(dst)
        if data['id']==key:return data['content']
    index=defaultdict(set)
    for rec,fs in old_paths():
        for k in fs:index[k].add(rec)
    torch.save(dict(id=key,content=dict(index)),dst)
    return index

def run(phases):
    known=defaultdict(set,base_index());output=[];collisions=[]
    for phase in phases:
        rows=pathset(phase);files=defaultdict(list)
        for val in rows:
            r=val[1];files[(r['domain'],r['file'])].append(val)
        for (dom,name),cases in files.items():
            frames=set();anchors={}
            for path,r,_ in cases:
                assert file_hash(path)==r['sha256']
                data=torch.load(path,map_location='cpu')
                for i,(x,y) in enumerate(zip(data['x'],data['y'])):
                    frames.update(frameids(x,y))
                    if phase in ('confirmation','replication'):
                        anchors.setdefault(r['raw_boundary'][i],set()).add(sha(x[:,-1]))
            assert all(len(values)==1 for values in anchors.values()),(phase,dom,name)
            count=defaultdict(int)
            for k in frames:
                for match in known[k]:count[match]+=1
            matches=[(old,n) for old,n in count.items() if n>=5]
            for old,n in sorted(matches):
                collisions.append(dict(phase=phase,domain=dom,file=name,match_phase=old[0],match_domain=old[1],match_file=old[2],matching_distinct_full_frames=n))
            rec=(phase,dom,name)
            for k in frames:known[k].add(rec)
            output.append(dict(phase=phase,domain=dom,file=name,distinct_frames=len(frames),unique=not matches,paired_boundaries=len(anchors)))
    for phase in phases:
        group=[r for r in output if r['phase']==phase];hits=[v for v in collisions if v['phase']==phase]
        (ROOT/f'{phase}_lineage.json').write_text(json.dumps(dict(files=group,matches=hits,rule='Entire original file excluded from sensitivity and from source fit/validation if at least five distinct complete 2-component physical velocity frames match an earlier file. All cadences pooled before computing equivalence.'),indent=2)+'\n')
        print(phase,len(group),sum(r['unique'] for r in group),len(hits),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('phases',nargs='+');ids=p.parse_args().phases
    if ids==['old']:base_index()
    else:run(ids)
