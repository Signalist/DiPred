"""Pin every issue kernel and every trained weight before held-out replay."""
from pathlib import Path
import json
import shutil
import hashlib
import subprocess
import sys
study=Path('research/feedback_identification')
exp=study/'experiments'
locked=exp/'frozen'
locked.mkdir(parents=True,exist_ok=True)
def freeze(name,run,event,mode='selected'):
    folder=Path('.cache/exports')/run
    events=[json.loads(line) for line in (folder/'events.jsonl').read_text().splitlines()]
    row=next(r for r in events if r.get('iteration')==event and r['event']=='iteration')
    log=json.loads((folder/row['verify_log']).read_text())
    score=json.loads(log['stdout'].strip().splitlines()[-1])
    commit=row['trial_commit']; file=name+'.py'
    source=subprocess.check_output(['git','show',commit+':'+str(study/'candidates/adapter.py')])
    (locked/file).write_bytes(source)
    (locked/name).mkdir(exist_ok=True)
    shutil.copyfile(Path(score['path'])/'models.json',locked/name/'models.json')
    return dict(commit=commit,file=file,code_sha=hashlib.sha256(source).hexdigest(),model_sha=score['model_sha'],
                mode=mode,event=row['outcome'],explore=score['path'],run=run,iteration=event)
if __name__=='__main__':
    run='reliability';index=int(sys.argv[1])
    arms={'observed_mean':freeze('observed_mean','ungated',1),'ungated':freeze('ungated','ungated',2),
          'without_B':freeze('without_B','ungated',2,'no_B'),
          'reliability':freeze('reliability',run,index)}
    (exp/'frozen.json').write_text(json.dumps(dict(arms=arms,primary='reliability',control='ungated',
           rule='Use this primary only if it satisfies predeclared constraints. No refit or reordering on outer domains.'),indent=2))

