"""Measure warm issue-only CPU time at matched information; stage sources are never mutated."""
from pathlib import Path
import sys,time,json,importlib.util,hashlib
import numpy as np
from threadpoolctl import threadpool_info
study=Path('research/feedback_identification')
sys.path.insert(0,str(study/'eval_protocol'))
from streams import MANIFEST,issues
r=next(r for r in MANIFEST['files'] if r['stage']=='train')
it=issues(r,42);next(it)
_,h,prev,ref,_,_=next(it)
lock=json.loads((study/'experiments/frozen.json').read_text())
results={}
for name,entry in lock['arms'].items():
    src=study/'experiments/frozen'/entry['file']
    spec=importlib.util.spec_from_file_location('bench_adapter',src)
    mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
    ck=json.loads((study/'experiments/frozen'/name/'models.json').read_text())
    weights=np.array(ck['42']['weights'])[1,:,None]
    def emit():
        q=mod.proposal(h,prev,ref)
        if entry['mode']=='no_B':return np.broadcast_to(q,ref.shape).copy()
        return (ref+weights*(q-ref)).astype('f4')
    a=emit()
    elapsed=[]
    for i in range(20):
        start=time.perf_counter();b=emit();elapsed.append((time.perf_counter()-start)*1000)
        assert np.array_equal(a,b)
    results[name]=dict(median_ms=np.median(elapsed),p95_ms=np.quantile(elapsed,.95),n=20)
print(json.dumps(dict(issue_only=results,blas=threadpool_info()),indent=2))

