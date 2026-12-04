"""Bind available measurements, historical source weights and official LTTTA interface."""
import hashlib
import zipfile
import pandas as pd
import torch
from research.diffusion_ts.data import prepare,read_cache
from .data import Native,configure,ROOT,RAW,OUT,CFG,digest,field,json,records,tape,write_json

def main():
    configure();native=Native();rows=[];previous=ROOT/'.cache/diffusion-ts'
    for role in ('fit','selection'):
        prepare(RAW,previous,'cuda',role)
        w,b,y,old=read_cache(previous,'cpu',role)
        matching=torch.cat([native(part.contiguous().cuda()).cpu() for part in w.split(12)])
        archival_diff=(matching-b).abs().max().item()
        assert archival_diff<5e-7,(role,archival_diff)
        byfile={}
        for i,rec in enumerate(old):byfile.setdefault(rec['file'],[]).append((i,rec))
        for rec in records(role):
            z=tape(role,rec)
            start0=z['records'][0]['start']
            for i,case in byfile[rec['file']]:
                j=(case['start']-start0)//20
                if j<0 or j>=len(z['b']) or z['records'][j]['start']!=case['start']:continue
                assert torch.equal(z['w'][j],w[i]) and torch.equal(z['w'][j+1],y[i])
                diff=(b[i]-z['b'][j]).abs().max().item()
                fresh=native(w[i:i+1].cuda()).cpu()[0]
                current_diff=(fresh-z['b'][j]).abs().max().item()
                assert current_diff<5e-7,(role,rec['file'],j,current_diff)
                rows.append(dict(role=role,file=rec['file'],start=case['start'],max_raw_diff=diff,
                                 published_batch=12,new_batch=1,old_same_batch=archival_diff,current_same_batch=current_diff,
                                 cross_batch_rms=(b[i]-z['b'][j]).square().mean().sqrt().item()))
    pd.DataFrame(rows).to_csv(OUT/'cache-replay.csv',index=False)
    sets={r:[x['file'] for x in records(r)] for r in ('fit','selection','locked12','historical22','short')}
    assert sum(map(len,sets.values()))==len(set.union(*map(set,sets.values())))
    pack=RAW.parents[1]/'code/realpde_t2_starting_kit_v6.zip'
    kit={}
    if pack.is_file():
        with zipfile.ZipFile(pack) as archive:
            for name in ('local_eval.py','submission_template.py','README.md'):
                data=archive.read('realpde_t2_starting_kit_v6/'+name)
                kit[name]=hashlib.sha256(data).hexdigest()
                if name=='README.md':assert b'two tiny synthetic trajectories' in data
                if name=='local_eval.py':assert b'INTERVAL = 20' in data and b'model.ttt_step(inp_norm, prev_target)' in data
    prior=json.loads((ROOT/'research/simpleres_regression/results/extended-lock.json').read_text())
    write_json(OUT/'sources.json',dict(source_commit=CFG['source'],offline_roles=sets,restored_SimpleRes=prior,
        native=json.loads((OUT/'data-fit.json').read_text())['native'],cross_check=len(rows),
        old_autonomous_cache_used=False,kit_members=kit,kit_sha=digest(pack) if kit else None,
        paper='https://arxiv.org/abs/2403.01742',official_TS='566307e6cf2d8095e58de4c6e3a6ae965b69b5b5',
        excluded='7575_0.h5 duplicates 6300_0.h5 (see parent TS sources); both 60-frame kit samples are synthetic per kit README.'))
if __name__=='__main__':main()
