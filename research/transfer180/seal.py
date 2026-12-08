"""Construct the cross-run parent ledger and freeze deployments before outer scoring."""
import json,shutil
from .registry import *
from .deploy_lock import record as record_sources

def seal():
    decisions={};ledger=[]
    for task in 'AB':
        refs=load(HERE/'protocol/references.json')[task]
        arms={n:dict(spec=s) for n,s in references(task).items()}
        retained=refs['reference'];qualified=[];examined=[]
        for source in sorted((RESULTS/'controller').glob(task+'*')):
            for line in (source/'events.jsonl').read_text().splitlines():
                e=json.loads(line)
                if e['event']=='error':
                    ledger.append(dict(run=source.name,task=task,commit=e.get('trial_commit'),
                        controller='error',execution_error=e['reason'],log=str((source/e['log']).relative_to(HERE))))
                    continue
                if e['event']!='iteration':continue
                head=e['trial_commit'];folder=CACHE/'trials'/task/head
                log=load(source/e['verify_log'])
                record=dict(run=source.name,task=task,commit=head,parent_commit=git('rev-parse',head+'^'),
                            controller=e['outcome'],guard=e['guard'],command=log['command'],seconds=log['duration_seconds'])
                if log['returncode']!=0:
                    record.update(execution_error=log['stderr']);ledger.append(record);continue
                score=load(folder/'measurement.json')
                assert score['head']==head
                node=score['node'];n=node['name']
                assert n not in arms
                dest=RESULTS/'trials'/task/n;dest.mkdir(parents=True,exist_ok=True)
                shutil.copyfile(folder/'measurement.json',dest/'measurement.json')
                ck={}
                for seed in SEEDS:
                    fr=folder/str(seed);to=dest/str(seed);to.mkdir(exist_ok=True)
                    for file in ('model.pt','fit.json'):shutil.copyfile(fr/file,to/file)
                    for file in ('receipts.csv.gz','leads.npz','windows.csv.gz','cost.json','score.json'):
                        shutil.copyfile(fr/'dev'/file,to/file)
                    if (fr/'dev/state.csv.gz').exists():shutil.copyfile(fr/'dev/state.csv.gz',to/'state.csv.gz')
                    if (fr/'terminal.pt').exists():shutil.copyfile(fr/'terminal.pt',to/'terminal.pt')
                    ck[str(seed)]=dict(path=str((to/'model.pt').relative_to(HERE)),sha=digest(to/'model.pt'))
                arms[n]=dict(spec=node['spec'],checkpoints=ck)
                record.update(node=node,metric=score['J'],gate=score['gate'],weights=ck,
                              evidence=str((dest/'measurement.json').relative_to(HERE)))
                ledger.append(record)
                if all(score['gate'].values()) and e['outcome']=='keep':qualified.append((score['J'],n))
                if (node['spec']['family']=='closed' and node['spec'].get('cross')) or node['spec'].get('objective')=='next':examined.append((score['J'],n))
        if qualified:retained=min(qualified)[1]
        decisions[task]=dict(reference=refs['reference'],primary=retained,examined=min(examined)[1],arms=arms)
    save(RESULTS/'lineage.json',ledger);save(HERE/'protocol/deploy.json',decisions);record_sources()
if __name__=='__main__':seal()
