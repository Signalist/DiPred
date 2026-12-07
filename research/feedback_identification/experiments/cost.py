"""Count actual issue archives, protected measurements and shared upstream dependencies separately."""
from pathlib import Path
import json,subprocess
root=Path('research/feedback_identification')
out=root/'experiments'
ledger=json.loads((out/'ledger.json').read_text())
sources=json.loads((out/'outer-sources.json').read_text())
def size(p):
    return sum(f.stat().st_size for f in p.rglob('*') if f.is_file())
elapsed={};guards=0
for r in ledger:
    elapsed[r['run']]=elapsed.get(r['run'],0)+r['wall_seconds']
for p in out.glob('*/logs/*guard.json'):
    guards+=json.loads(p.read_text())['duration_seconds']
by_stage={}
for stage,group in sources.items():
    by_stage[stage]=sum(json.loads((Path(v)/'result.json').read_text())['seconds'] for v in group.values())
archive=Path('.cache/feedback-runs')
res=dict(controller_verify_seconds=elapsed,controller_guard_seconds=guards,
         outer_score_seconds=by_stage,all_measurement_bytes=size(archive),
         physical_issue_bytes=sum(p.stat().st_size for p in archive.rglob('*.f32')),
         packed_H_bytes=size(Path('.cache/feedback-inputs')),controller_device='CPU / single BLAS thread',
         new_GPU_updates=0,shared_native_cache='upstream reused, excluded from new bytes')
(out/'cost.json').write_text(json.dumps(res,indent=2))
