"""Run one foreground family and export the unmodified native records after termination."""
import json,shutil,subprocess,sys
from pathlib import Path
from .common import *
BASE=SOURCE/'.cache/feedback-research'
CTL=[str(BASE/'python/bin/python3'),str(BASE/'controller/scripts/autoresearch.py')]
SCHEDULE={
 'stats':('mechanism',['exact']),
 'solvers':('B',['frozen','last','prefix','window','prefix_half','prefix_two','prefix_warm','exact','last_exact','repeat2','duplicate_exact']),
 'parents':('B',['B3_frozen','B3_original','B3_seq','B3parent_frozen','B3parent_cum','shared_frozen','shared_cum']),
 'learn':('B',['prior_support','prior_next','basis_support','basis_next','basis_next_frozen','basis_direct']),
 'anchor':('A',['fit_zero','fit_global','fit_edge','fit_interior','fit_mean','fit_last','fit_anomaly','fit_shuffle','fit_full']),
 'state':('A',['state_current','state_mean','state_order'])}
def invoke(*args):
    p=subprocess.run(CTL+list(args),capture_output=True,text=True)
    if p.returncode:raise RuntimeError(p.stderr+p.stdout)
    return p.stdout
def family(label):
    task,queue=SCHEDULE[label];src=ROOT/'autoresearch-results';dest=RESULTS/'controller'/label
    ref=REF.get(task,'cum');node=HERE/'candidates'/task/'node.json'
    assert load(node)['name']==ref
    goal='Retrospective mature-statistics permutation residual' if task=='mechanism' else 'Improve '+task+' under fixed domain, absolute and terminal protections: '+label
    cmd='OPENBLAS_NUM_THREADS=1 python -B -m research.ident180.score '
    out=invoke('init','--repo','.','--goal',goal,'--scope',str(node.parent.relative_to(ROOT)),
        '--metric-name','J','--metric-key','J','--direction','lower','--target','1e-9' if task=='mechanism' else '.95',
        '--verify',cmd+'measure '+task,'--guard',cmd+'guard '+task,'--max-iterations',str(len(queue)),'--timeout-seconds','1500')
    for n in queue:
        save(node,{'name':n});out=invoke('finish','--repo','.','--description',n);evt=json.loads(out)
        print(n,evt,flush=True)
        e=[json.loads(x) for x in (src/'events.jsonl').read_text().splitlines() if json.loads(x)['event']=='iteration'][-1]
        v=load(src/e['verify_log']);assert v['returncode']==0,v['stderr']
        if evt['status']!='active':break
    dest.mkdir(exist_ok=True,parents=True)
    for name,op in [('status.json',['status']),('history.tsv',['history','--format','tsv'])]:
        (dest/name).write_text(invoke(*op,'--repo','.'))
    invoke('report','--repo','.')
    for f in ('run.json','events.jsonl','report.html'):shutil.copyfile(src/f,dest/f)
    shutil.copytree(src/'logs',dest/'logs')
    invoke('archive','--repo','.')
    subprocess.run(['git','add','--',str(dest.relative_to(ROOT))],check=True)
    subprocess.run(['git','commit','-qm','Archive native foreground '+label+' evidence'],check=True)
    if load(node)['name']!=ref:
        save(node,{'name':ref});subprocess.run(['git','add','--',str(node)],check=True)
        subprocess.run(['git','commit','-qm','Start subsequent research families at the immutable reference'],check=True)
if __name__=='__main__':family(sys.argv[1])
