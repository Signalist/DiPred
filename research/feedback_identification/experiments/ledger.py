"""Join immutable controller events to measured file/seed outcomes and checkpoint receipts."""
import json,hashlib,subprocess
from pathlib import Path
import pandas as pd
root=Path('research/feedback_identification')
rows=[]
for run in ('integration','ungated','reliability'):
    folder=root/'experiments'/run
    cfg=json.loads((folder/'run.json').read_text())
    events=[json.loads(s) for s in (folder/'events.jsonl').read_text().splitlines()]
    for e in events:
        if e['event'] not in ('baseline','iteration'): continue
        trial=e.get('trial_commit') or e['head']
        item=dict(run=run,run_id=cfg['run_id'],event=e.get('outcome',e['event']),iteration=e.get('iteration',0),description=e.get('description'),
                  parent=subprocess.check_output(['git','rev-parse',trial+'^'],text=True).strip(),commit=trial,
                  revert=e.get('revert_commit'),guard=e.get('guard'),upstream='0089369d803a2f3fa2a804aaf854c194cbc00241',
                  seeds=[42,7,109],max_seconds=900,verify=cfg['metric']['command'],guard_command=cfg['guard'],
                  time=e['time'],manifest=hashlib.sha256((root/'eval_protocol/manifest.json').read_bytes()).hexdigest())
        log=json.loads((folder/e['verify_log']).read_text())
        item.update(returncode=log['returncode'],wall_seconds=log['duration_seconds'])
        if log['returncode']==0:
            result=json.loads(log['stdout'].strip().splitlines()[-1])
            dest=Path(result['path'])
            item.update(metrics=result,storage_bytes=sum(f.stat().st_size for f in dest.glob('*') if f.is_file()))
            checkpoint=json.loads((dest/'models.json').read_text())
            item['selected_epoch']={s:min(v['curve'],key=lambda r:r['inner_excess'])['epoch'] if v['curve'] else 0 for s,v in checkpoint.items()}
            item['training']={s:({'updates':v['curve'][-1]['updates'],'query_exposures':v['curve'][-1]['exposures']} if v['curve'] else {}) for s,v in checkpoint.items()}
        rows.append(item)
(root/'experiments/ledger.json').write_text(json.dumps(rows,indent=2))

