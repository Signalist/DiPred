"""Execute sealed assessment stages with the same integrity checks as the screening loop."""
import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from registry import ROOT,read,save,sha
from loop import verify,append,git

def main(stage,roles):
    lock=read(ROOT/'candidate_lock.json')
    for k,p in [('design','models/routing.py'),('distribution','frozen_eval/risk.py'),('assess','assess.py')]:
        assert lock[k]==sha(ROOT/p)
    dest=ROOT/'runs'/stage
    dest.mkdir(exist_ok=False)
    cmd=[sys.executable,'assess.py',*roles] if stage.startswith('D') else [sys.executable,'replay.py']
    roles_for_check=['fit',*roles]
    receipt=dict(experiment_id=stage,hypothesis_id='H4' if stage.startswith('D') else 'audit',
        parent='P06',commit=git('rev-parse','HEAD'),command=cmd,before=verify(roles_for_check),
        source_lock=sha(ROOT/'candidate_lock.json'),budget_seconds=1500)
    start=time.perf_counter()
    with (dest/'run.log').open('w') as f:
        try:subprocess.run(cmd,cwd=ROOT,stdout=f,stderr=subprocess.STDOUT,timeout=1500,check=True)
        except (subprocess.SubprocessError,OSError) as e:
            receipt.update(error=str(e),status='crash',metric=None)
        else:receipt['status']='measured'
    receipt['wall_seconds']=time.perf_counter()-start
    receipt['after']=verify(roles_for_check)
    save(dest/'receipt.json',receipt)
    append(ROOT/'evidence.jsonl',receipt)
    print(stage,receipt['status'],receipt['wall_seconds'])
    if receipt['status']=='crash':raise SystemExit(1)
if __name__=='__main__':main(sys.argv[1],sys.argv[2:])
