"""Immutable dev measurement for foreground controller trials."""
import json,sys
from .evaluate import run
from .common import *
from research.transfer180.score import compare,summarize

def measure(task):
    verify_sources()
    name=load(HERE/'candidates'/task/'node.json')['name']
    if task=='mechanism':
        from .order import run as order
        score=order(name)
    else:
        r=[run(task,name,seed,'dev') for seed in SEEDS]
        ref=load(PARENT/'protocol/references.json')[task]['dev']
        score=compare(task,summarize(r),ref)
        assert score['gate']['finite']
        if name==REF[task]:assert abs(score['J']-1)<1e-8
    d=CACHE/'scores'/task;d.mkdir(exist_ok=True,parents=True)
    save(d/(name+'.json'),dict(name=name,task=task,**score))
    print(json.dumps(dict(name=name,J=score['J'])),flush=True)

def verify_sources():
    for path,tag in load(HERE/'protocol/search-lock.json').items():
        assert digest(ROOT/path)==tag,path

def guard(task):
    verify_sources();name=load(HERE/'candidates'/task/'node.json')['name'];s=load(CACHE/'scores'/task/(name+'.json'))
    if task=='mechanism':assert s['finite'] and s['rows']==len(rows('dev'))*3*8
    elif name==REF[task]:assert abs(s['J']-1)<1e-8
    else:assert all(s['gate'].values()),s['gate']
    print(json.dumps({'passed':True,'J':s['J']}))
if __name__=='__main__':{'measure':measure,'guard':guard}[sys.argv[1]](sys.argv[2])
