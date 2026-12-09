"""Seal methodological choices and all experiment checkpoints before confirmation."""
import json,shutil
from .score import verify_sources
from .models import *

def seal():
    verify_sources();primary={};examined={};arms={};weights={};ledger=[]
    for f in sorted((RESULTS/'controller').glob('*/events.jsonl')):
        cfg=load(f.parent/'run.json');task=Path(cfg['scope'][0]).name
        for event in [json.loads(l) for l in f.read_text().splitlines()]:
            if event['event']!='iteration':continue
            name=event['description'];log=load(f.parent/event['verify_log']);assert log['returncode']==0
            score=load(CACHE/'scores'/task/(name+'.json'))
            ledger.append(dict(task=task,node=name,run=f.parent.name,trial=event['trial_commit'],outcome=event['outcome'],
                guard=event['guard'],J=score['J'],seconds=log['duration_seconds'],evidence=str(f.relative_to(HERE)),gate=score.get('gate')))
    from .controller import SCHEDULE
    for label,(task,queue) in SCHEDULE.items():
        observed=[r['node'] for r in ledger if r['run'].split('-remaining-')[0]==label]
        assert sorted(observed)==sorted(queue),(label,observed)
    for task in 'AB':
        arms[task]=names(task);weights[task]={}
        scored=[r for r in ledger if r['task']==task]
        eligible=[r for r in scored if r['outcome']=='keep' and all(r['gate'].values())]
        primary[task]=min(eligible,key=lambda r:r['J'])['node'] if eligible else REF[task]
        pool=[r for r in scored if (r['node'].startswith('state_') if task=='A' else r['node'] in ('prior_next','basis_next'))]
        examined[task]=min(pool,key=lambda r:r['J'])['node']
        for name in arms[task]:
            key=fit_name(task,name)
            if key is None:continue
            weights[task][name]={}
            for seed in SEEDS:
                ck=checkpoint(task,name,seed);dest=RESULTS/'weights'/task/key/str(seed);dest.mkdir(parents=True,exist_ok=True)
                for f in ('model.pt','fit.json'):
                    if not (dest/f).exists():shutil.copyfile(ck.parent/f,dest/f)
                assert digest(dest/'model.pt')==digest(ck)
                weights[task][name][str(seed)]=digest(ck)
    for d in (CACHE/'scores').iterdir():
        shutil.copytree(d,RESULTS/'development'/d.name,dirs_exist_ok=True)
    shutil.copytree(CACHE/'diagnostic',RESULTS/'order',dirs_exist_ok=True)
    save(RESULTS/'lineage.json',ledger)
    sources=load(HERE/'protocol/search-lock.json')
    fixed=source_hash()
    assert fixed==load(RESULTS/'audit.json')['hashes']
    sources.update(fixed)
    for name in ['research/transfer180/online.py','research/transfer180/baseline.py','research/transfer180/common.py',
                 'research/protocol180/results/outer-lock.json','research/protocol180/models.py','research/protocol180/release/outer.py',
                 'research/ident180/confirm.py','research/ident180/deploy.py','research/ident180/protocol/CONFIRMATION.md']:
        sources[name]=digest(ROOT/name)
    save(HERE/'protocol/seal.json',dict(arms=arms,primary=primary,examined=examined,weights=weights,source=sources,
        actual_replay={t:list(dict.fromkeys([REF[t],primary[t],examined[t]]+(['fit_full','state_mean'] if t=='A' else ['basis_next','exact']))) for t in 'AB'}))
if __name__=='__main__':seal()
