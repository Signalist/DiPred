"""Produce and independently verify the release inventory."""
import argparse
from collections import defaultdict
from datetime import datetime,timezone
from pathlib import Path
import numpy as np
import torch
from .common import CACHE, FIG, OUT, ROOT, START, atomic_json, read_csv, read_json, sha
from .figures import draw
from .report import make


def budget():
    fit=read_csv(OUT/'fit_budget.csv')
    now=datetime.now(timezone.utc)
    updates=sum(int(r['updates']) for r in fit)
    assert updates==15000
    values=dict(start_utc=START,report_utc=now.isoformat(),wall_to_report_seconds=(now-datetime.fromisoformat(START)).total_seconds(),
                limit_seconds=3600,max_updates=24000,actual_updates=updates,
                training_loop_seconds=sum(float(r['training_seconds']) for r in fit),
                loop_definition='GPU training loop wall time, includes synchronized evaluations and saves; overlapping components are not additive wall-clock time',
                optimizer_configs=7,formal_candidates=['DelayTransfer','WindowModes'],formal_cnn_fits=1,full_cnn_mechanism_controls=1,
                loss_screening_configs=4,analytic_optim_updates=0,external_teacher_fits=0,
                repeated_pure_control_updates=500,technical_recovery_updates=0,
                saved_cache_restore_seconds={r['arm']:float(r['cache_restore_seconds']) for r in fit if r['cache_restore_seconds']},
                data_time_definition='train/dev loading, Native identity checks and dev assembly on the fitting invocation; some costs shared across arms',
                analytic_seconds={k:read_json(OUT/f'{k}.json')['seconds'] for k in ('spectral_screening','modes_screening','modes_main','patch_screening','development_analytic')},
                probe_seconds=read_json(CACHE/'probe_time.json')['seconds'] if (CACHE/'probe_time.json').exists() else None,
                technical_recovery='GPU eigen failure in patch probe before any optimizer updates; CPU LAPACK on identical matrices. Re-solved BandRidge from identical training inputs to archive rapid weights.',
                pressure='Neither pre-registered stress condition triggered: 492-window gain vs A-simple <=1%; no pressure fits.',
                actual_last_new_experiment_utc='2026-11-30T02:57:00+00:00')
    atomic_json(OUT/'experiment_budget.json',values)


def numerical(require_replay=True):
    f=read_json(OUT/'FROZEN.json')
    for k,h in f['bindings'].items():
        assert sha(OUT/k)==h,k
    for kind in ('source','checkpoints'):
        for k,h in f[kind].items():
            assert sha(ROOT/k)==h,k
    v=read_json(OUT/'verification.json')
    assert v['freeze_sha256']==sha(OUT/'FROZEN.json') and v['zero_is_native'] and v['oracle_error']<1e-15
    assert all(r['changed_truth_identical'] and r['absolute_delta']<1e-15 for r in v['independent'])
    assert len(v['independent'])==14 and v['denoising']==[99,66,33,0]
    for k in ('MAG','DIR','VEL','ACC'):
        assert v['math'][k]['truth_loss']==v['math'][k]['truth_grad']==0
    scores=read_csv(OUT/'scores.csv'); leads=read_csv(OUT/'leads.csv'); tracks=read_csv(OUT/'trajectories.csv')
    key=lambda r:(r['split'],r['arm'])
    by_lead,by_track=defaultdict(list),defaultdict(list)
    for r in leads:
        by_lead[key(r)].append(r)
    for r in tracks:
        by_track[key(r)].append(r)
    maxerr=0
    assert len(scores)==len(set(map(key,scores)))==119 and len(leads)==len(scores)*20
    for r in scores:
        assert sorted(int(d['lead']) for d in by_lead[key(r)])==list(range(1,21))
        assert len(by_track[key(r)])==int(r['tracks'])==12
        mse=float(r['mse'])
        for avg in [np.mean([float(z['mse']) for z in a]) for a in [by_lead[key(r)],by_track[key(r)]]]:
            maxerr=max(maxerr,abs(mse-avg))
        assert abs(float(r['native_mse'])-mse-(2*float(r['C'])-float(r['U'])))<1e-14
    assert maxerr<1e-15
    arr=read_csv(OUT/'history_interventions.csv')
    assert len(arr)==420 and len({(r['split'],r['arm'],r['intervention'],r['lead']) for r in arr})==len(arr)
    assert {r['intervention'] for r in arr}==set(f['history_interventions'])
    expected={'development':24,'development_extended':492,'historical_test':24,'period':96,'period_new':48,'period_extended':168,'historical_unique':264}
    assert all(int(r['windows'])==expected[r['split']] for r in scores)
    rec=read_json(OUT/'protocol.json')
    quick=rec['quick']
    assert len({(r['file'],r['start']) for r in quick})==72
    assert set(sum(c['file']==s for c in quick) for s in {r['file'] for r in quick})=={6}
    for c in quick:
        assert c['history'][1]==c['target'][0] and c['history'][0]+20==c['target'][0]
    cp=read_csv(OUT/'training.csv')
    for row in cp:
        assert sha(ROOT/row['path'])==row['sha256']
        assert all(torch.isfinite(v).all() for v in torch.load(ROOT/row['path'],map_location='cpu',weights_only=True).values())
    ax=read_json(OUT/'auxiliary.json')['rows'][0]
    a=torch.load(ROOT/ax['path'],map_location='cpu',weights_only=True)
    b=torch.load(OUT/'checkpoints/Delay_1500.pt',map_location='cpu',weights_only=True)
    diff=max(float((a[k]-b[k]).abs().max()) for k in a)
    assert diff<1e-6
    assert sum(int(r['updates']) for r in read_csv(OUT/'fit_budget.csv'))==15000
    if require_replay:
        rep=read_json(OUT/'independent_replay.json')
        assert rep['freeze_sha256']==v['freeze_sha256']
        assert len(rep['cpu_forward'])==24 and rep['actual_denoising']==[99,66,33,0]*2
        assert max(rep['aggregate_replay_errors'].values())<1e-7 and rep['training_kernel_max_error']<1e-9
    return dict(scores=len(scores),lead_cells=len(leads),tracks=len(tracks),cohorts=expected,
                full_lead_mean_max_difference=maxerr,duplicate_control_max_weight_difference=diff,
                history_conditions=len(arr),optimizer_updates=15000,independent_forward_windows=24)


def generate():
    budget()
    make()
    draw()
    if not (OUT/'independent_replay.json').exists():
        return
    proof=numerical()
    files={str(p.relative_to(OUT)):sha(p) for p in sorted(OUT.rglob('*')) if p.is_file() and p.name!='artifact_audit.json'}
    code={str(p.relative_to(ROOT)):sha(p) for p in sorted((ROOT/'research'/OUT.name).glob('*.py'))}
    figures={p.name:sha(p) for p in sorted(FIG.glob('*.png'))}
    assert len(figures)==8
    assert all('★' in r['mark'] for r in read_csv(OUT/'retained_methods.csv'))
    assert len(read_json(OUT/'idea_registry.json'))>=8
    audit=dict(passed=True,freeze_sha256=sha(OUT/'FROZEN.json'),files=files,source_files=code,figures=figures,**proof)
    atomic_json(OUT/'artifact_audit.json',audit)


def verify():
    audit=read_json(OUT/'artifact_audit.json')
    assert audit['passed'] and audit['freeze_sha256']==sha(OUT/'FROZEN.json')
    for root,field in [(OUT,'files'),(ROOT,'source_files'),(FIG,'figures')]:
        for p,v in audit[field].items():
            assert sha(root/p)==v,p
    assert all(audit[k]==v for k,v in numerical().items())
    print('AUDIT VERIFIED',audit['scores'],audit['lead_cells'],len(audit['figures']),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('action',choices=('generate','verify'))
    args=p.parse_args()
    globals()[args.action]()
