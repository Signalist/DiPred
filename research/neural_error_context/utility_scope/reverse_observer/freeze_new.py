"""Bind predeclared models and upstream dependency identities to both facility lists."""
import json
from pathlib import Path
from fresh_score import HERE, SCOPE, SPATIAL, MIX, PHASE, models
from cohorts.ntnu.new_panel import REPO, bind, model_hashes
from panel_data import unique_write
from state_data import file_hash

def main():
    previous=SCOPE/'fixed_center/prospective_lock.json'
    hashes=json.loads(previous.read_text())['files']
    for name,sha in hashes.items():
        if file_hash(REPO/name)!=sha:
            raise RuntimeError(f'Upstream identity changed: {name}')
    paths={previous, SCOPE/'reverse_review/mix.py', SCOPE/'reverse_review/COMBINER_SHA256.txt'}
    for paths_here in ([HERE/name for name in ('issued.py','reverse_net.py','observer_field.py','spatial_cycle.py','fit_spatial.py','ordinary.py','train_repair.py','fit_reverse.py','expanded.py','issue_spatial.py','issue_reverse.py','intervention.py','score_observer.py','fresh_score.py','freeze_new.py','facility_summary.py','compare_hashes.py','prefetch_ntnu.py')],HERE.glob('*PROTOCOL.md'),[HERE/(name+'_identity.json') for name in ('fit','sim_fit','source_selection','sim_validation','train','valid')]):
        paths.update(paths_here)
    paths.update(HERE/n for n in ('expanded_plan.json','expanded_ledger.json','reverse_wake.pt','reverse_expanded.pt','expanded_hist_affine_42_1200.pt','SIGN_INTERVENTION.md'))
    for name in ('env.sh','shadow_net.py','shadow_data.py','plain_comparator.py','strong_anchor.py','issue_shadow.py','active_history.py','no_support.py','strong/ordinary_comparator.json','strong/no_update_42_900.pt'):
        paths.add(SCOPE/'shadow_operator'/name)
    for name in ('phase_net.py','time_clock.py','train_phase.py','train_clock.py','local_data.py','freeze_900.json','frozen_heads.py'):
        paths.add(SCOPE/'phase_repair'/name)
    for arm in PHASE:
        stem=f'{arm}_42_900'
        for ext in ('.pt','_curve.csv','_receipt.json'):
            paths.add(SCOPE/'phase_repair'/(stem+ext))
    for track,method in MIX:
        paths.add(SCOPE/'reverse_review'/f'{track}_{method}.pt')
    for tag in ['_'.join(map(str,k)) for k in models()]+['spatial_'+'_'.join(map(str,k)) for k in SPATIAL]:
        import pandas as pd
        curve=HERE/f'{tag}_curve.csv'
        log=pd.read_csv(curve)
        updates=log['step'] if 'step' in log else log['update']
        if updates.max()!=int(tag.rsplit('_',1)[1]):
            raise ValueError('unfinished '+tag)
        paths.update((curve,HERE/(tag+'.pt')))
    for path in paths:hashes[str(path.relative_to(REPO))]=file_hash(path)
    dst=HERE/'prospective_lock.json'
    unique_write(dst,dict(original_primary='obs_expanded_signed_42_1200',spatial_primary='spatial_signed_42_1200',primary_spatial_control='spatial_none_42_1200',protocol='FRESH_PROTOCOL.md',files=hashes))
    print(len(hashes),model_hashes(dst),flush=True)
    for role in ('ntnu','meshgraphnets'):print(role,bind(role,dst),flush=True)

if __name__=='__main__':main()
