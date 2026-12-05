"""Lock a complete source-selected inference and scoring plan before velocities are opened."""
import argparse
import json
from pathlib import Path
from dataset_v5 import ROOT,file_hash
from state_data import CHECKPOINT,OUT,UNIT
from fit_state import WEIGHTS
from budget_lib import weights as wide_weights

def freeze(role,plan):
    target=ROOT/f'freeze_{role}.json'
    if target.exists():raise RuntimeError('Existing lock is immutable: '+str(target))
    if (ROOT/f'{role}_cache.json').exists():raise RuntimeError('A prospective cache already exists')
    cfg=json.loads((ROOT/plan).read_text())
    paths=set()
    def add(p):
        p=Path(p).resolve();paths.add(p)
    for name in (plan,'FREEZE_POLICY.md','reservation.json','sim_validation_supplement.json','sim_fit_lineage.json','sim_validation_lineage.json','sim_fit_cache.json','sim_validation_cache.json','dataset_v5.py','issue_v5_cache.py','lineage.py','report_fields.py','unified_field.py','unified_score.py','spectral_history.py','spectral_state.py','freeze_panel.py','innovation_geometry.py','projected_issue.py','anchored_transfer.py','transport_stencil.py','spec_x_only_orig_42.pt','setup.sh'):
        add(ROOT/name)
    combo_name='combination/fast_multi_seeds42_lock.json';add(ROOT/combo_name)
    combos=json.loads((ROOT/combo_name).read_text())['sha256']
    for name,sha in combos.items():
        path=(ROOT.parent/name).resolve()
        assert file_hash(path)==sha,name
        add(path)
    for group in ('signed/mixed_source/field.py','signed/mixed_source/io_mixed.py','signed/operator_net.py'):
        add(ROOT/group)
    for key in cfg['candidates']:
        group,tag,arm,seed=key.split('/')
        if group=='neural':
            add(ROOT/'signed'/'mixed_source'/f'{tag}_{arm}_{seed}_1500.pt')
            log=ROOT/'signed'/'mixed_source'/f'{tag}_{arm}_{seed}_1500_curve.csv'
            import csv
            assert int(list(csv.DictReader(log.open()))[-1]['update'])==1500,key
        else:
            add(ROOT/f'{group}_{arm}_{tag}_{seed}.pt')
            log=ROOT/(f'project_{arm}_{tag}_{seed}_curve.csv' if group=='project' else f'anchor_{arm}_{tag}_{seed}.csv')
            import csv
            assert int(list(csv.DictReader(log.open()))[-1]['step'])==(1500 if group=='project' else 1800),key
        add(log)
    from fit_state import path
    for p in (CHECKPOINT,WEIGHTS/'normalization.pt',path('direct_long',42),path('simple_fit',42),OUT/'cache.json',wide_weights('correlated',72,'full',4800),ROOT.parent/'residual_joint_law/difference.pt',ROOT.parent/'transferable_residuals/mean/biv_42_2250.pt',ROOT.parent/'transferable_residuals/reference/history_adapt/direct_42.pt'):
        add(p)
    for p in cfg.get('extra_dependencies',[]):add(ROOT/p)
    import os
    files={os.path.relpath(p,ROOT):file_hash(p) for p in sorted(paths)}
    cfg.update(role=role,files=files,reservation_sha256=file_hash(ROOT/'reservation.json'),split_history='new prospective first decoding after freezing; inherited source and five external v4 waves previously opened')
    target.write_text(json.dumps(cfg,sort_keys=True,indent=2)+'\n')
    print(target.name,file_hash(target),len(files),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('role',choices=['confirmation','replication']);p.add_argument('plan');a=p.parse_args();freeze(a.role,a.plan)
