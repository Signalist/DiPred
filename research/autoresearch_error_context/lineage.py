"""Audit exact velocity frames and consecutive physical pieces independent of any scores."""
from collections import defaultdict,Counter
from pathlib import Path
import hashlib
import torch
from registry import ROOT,DEPS,read,save,sha
import pandas as pd

def digest(seq):
    return hashlib.sha256(''.join(seq).encode()).hexdigest()
def audit():
    prior=torch.load('/tmp/dipred-neural-error-v5/checked/old-index.pt',map_location='cpu')
    old=prior['content']
    receipts=[];index=defaultdict(set);known_seq=defaultdict(set);raw={}
    # Imported old index includes previous real-source training, legacy and v4 panels.
    # Extended v5 caches are checked independently of their historic score.
    old5=defaultdict(set)
    for role in ('sim_fit','sim_validation','confirmation','replication'):
        info=read(DEPS/'neural_error_context'/(role+'_cache.json'))
        for r in info['records']:
            q=Path('/tmp/dipred-neural-error-v5')/role/r['cache']
            z=torch.load(q,map_location='cpu')
            assert sha(q)==r['sha256']
            for uv in torch.cat([z['x'],z['y']],2).transpose(1,2):
                ids=[hashlib.sha256(t.contiguous().numpy().tobytes()).hexdigest() for t in uv]
                for j in range(36):
                    old5[digest(ids[j:j+5])].add((role,r['domain'],r['file']))
    for role in ('fit','validation','outer','old_panel','fresh'):
        recs=read(ROOT/'frozen_eval'/('data_'+role+'.json'))
        grouped=defaultdict(list)
        for r in recs:grouped[(r['rows'][0]['domain'],r['rows'][0]['file'])].append(r)
        for (dom,name),rs in grouped.items():
            frames=set();seq=set();starts=set();rawids=set()
            for r in rs:
                if r['raw_uv_sha256']:rawids.add(r['raw_uv_sha256'])
                for row,window in zip(r['rows'],r['frames']):
                    frames.update(window);starts.add(digest(window[:20]))
                    seq.update(digest(window[j:j+5]) for j in range(36))
            match=Counter(k for f in frames for k in index[f])
            earlier=Counter(k for f in frames for k in old.get(bytes.fromhex(f),()))
            pastseq=Counter(k for s in seq for k in known_seq[s])
            v5seq=Counter(k for s in seq for k in old5[s])
            # Imported sources necessarily match themselves; remove the previous registration
            # of the same file. Retain aliases and all campaign cross-role reuse.
            historic=[k for k,n in earlier.items() if n>=5 and k[-1]!=name]
            hist5=[k for k in v5seq if k[-2:]!=(dom,name)]
            aliases=[k for k,n in match.items() if n>=5]
            exact_reused=any(k in raw for k in rawids)
            for k in rawids:raw[k]=(role,dom,name)
            receipts.append(dict(role=role,domain=dom,file=name,distinct_frames=len(frames),
              sequences=len(seq),starts=len(starts),same_start_other_file=sum(bool(known_seq.get(k)) for k in starts),
              consecutive_matches=str(dict(pastseq)),prior_v5_matches=str(hist5),raw_whole_match=exact_reused,
              stream_sha='|'.join(rawids),previous_alternate_names=str(historic),matching_files=str(aliases),
              unique=not (aliases or historic or hist5 or exact_reused)))
            for f in frames:index[f].add((role,dom,name))
            for s in seq|starts:known_seq[s].add((role,dom,name))
    pd.DataFrame(receipts).to_csv(ROOT/'lineage.csv',index=False)
if __name__=='__main__':audit()
