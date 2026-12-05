"""Pin all candidate and comparator identities before first panel use."""
import hashlib
import json
import subprocess
from pathlib import Path
from state_data import CHECKPOINT, file_hash, PROTOCOL
from fit_state import WEIGHTS
from transfer import ALT, KIT, PANEL, ROOT

FINE=[('fine',42,'_long'),('fine',42,''),('coarse',42,''),('physical',42,'')]
CHECKPOINTS=['objective_joint_42.pt','objective_local_42.pt','temporal.pt',
             'budget_correlated_72_full_4800.pt','coupled_haarscore_42_best.pt','coupled_pixelscore_42_best.pt',
             '../residual_joint_law/law_all.pt','../residual_joint_law/difference.pt',
             '../conditional_residual_transport/flow_correlated_best.pt','../conditional_residual_transport/audit_scalar.pt']
CHECKPOINTS.extend(f'fine_{a}_{seed}{tag}.pt' for a,seed,tag in FINE)

if __name__=='__main__':
    from error_transfer.single_window_residual import checkpoint
    from error_transfer.single_window_stage_linear import TAG as LINEAR
    from error_transfer.single_window_condition_transport import TAG as PRIOR
    paths=[CHECKPOINT,PROTOCOL,WEIGHTS/'direct_long_42_best.pt',WEIGHTS/'normalization.pt',
           checkpoint('simple',42),checkpoint('linear_decoder',0,LINEAR),checkpoint('flow_current',0,PRIOR),
           ALT,KIT/'example_data/mean_std_real.pt']
    obj=dict(weights={p:file_hash(ROOT/p) for p in CHECKPOINTS},panel=file_hash(PANEL),fine=FINE,
             code={p:file_hash(ROOT/p) for p in ['transfer.py','budget_lib.py','coupled_model.py','fine_point.py','temporal_control.py','objectives.py']},
             external={p.name:file_hash(p) for p in paths},sample_seed='30014 + deterministic file index',
             arms='Fixed in transfer.py. Matched fine/coarse/physical are 1200 steps; strong promoted fine uses 2400 steps.',
             calibration='All trained on original fit files; transferred as-is.')
    p=ROOT/'transfer_freeze.json'
    body=json.dumps(obj,indent=2)+'\n'
    if p.exists():
        original=json.loads(p.read_text())
        if {k:v for k,v in original.items() if k!='code'}!={k:v for k,v in json.loads(body).items() if k!='code'}:
            raise ValueError('Transfer weights, protocol or panel changed')
        for name,sha in original['code'].items():
            if obj['code'][name]!=sha:
                path='2ea7478:research/residual_campaign/'+name
                snapshot=subprocess.check_output(['git','show',path],cwd=ROOT)
                if hashlib.sha256(snapshot).hexdigest()!=sha:
                    raise ValueError('Missing frozen code snapshot: '+name)
        print('Verified original protocol, weights, and frozen code identities')
    else:
        p.write_text(body)
