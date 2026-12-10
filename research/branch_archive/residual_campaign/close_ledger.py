"""Merge run receipts and preserve null metrics for invalid attempts."""
import hashlib
import json
from pathlib import Path
import pandas as pd

ROOT=Path(__file__).resolve().parent


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def records(name):
    return [json.loads(line) for line in (ROOT/name).read_text().splitlines()]


def main():
    base='1db2baf9cbb73a8ef2a44f10b22ae677fec56bf3'
    out=[r for r in records('EXPERIMENTS.jsonl') if r['status']=='registered']
    out+=records('budget_runs.jsonl')+records('budget_journal.jsonl')+records('COUPLED_EXPERIMENTS.jsonl')+records('wide_confirmation/budget_runs.jsonl')
    for r in pd.read_csv(ROOT/'fine_runs.csv').to_dict('records'):
        out.append(dict(run_id=r['run'][:-len('_steps.csv.gz')],
            status='completed',config=r['arm'],weight_file=r['checkpoint'],weight_sha256=r['sha256'],
            metric='source physical MSE',metrics=r['best_source_mse'],seed=r['seed'],updates=r['updates'],
            source_step=r['best_step'],seconds=r['elapsed_seconds'],trainable=r['trainable_parameters'],
            code='fine_manifest.json',batch=r['batch']))
    for prefix,script,m in [('objective','objectives.py','source_q123'),('location','location.py','source_crps'),('temporal','temporal_control.py','source_nll')]:
        for p in sorted(ROOT.glob(prefix+'*_curve.csv')):
            df=pd.read_csv(p);tag=p.name[:-10];w=tag+'.pt'
            out.append(dict(run_id=tag,status='completed',weight_file=w,weight_sha256=digest(ROOT/w),code=script,
                  code_sha256=digest(ROOT/script),metric=m,metrics=float(df[m].min()),curve=p.name,updates=int(df.step.max()),
                  observed_seconds=float(df.seconds.max()) if 'seconds' in df else None,hardware='shared A100'))
    for tag,path,description,n in [('transfer','transfer_pairs.csv','two geometries, three references, K32 iid',48),
             ('cross','centre_cross_windows.csv.gz','cross issued conditioning and remaining error; two optimizer seeds',48),
             ('post','post_panel_pairs.csv','post-opening absolute physics and time-only matched readouts',48),
             ('warning','alignment_probe_summary.csv','fixed source-fit signs, tested on historical and external files',None),
             ('third_seed_replication','wide_confirmation/queries_pairs.csv','file-paired three-seed confirmation',None),
             ('e0_replay','issue_checks.csv','matched real input batch issue/cached replay, max absolute error',2)]:
        out.append(dict(run_id=tag,status='completed',config=description,windows=n,table=path,table_sha256=digest(ROOT/path),metrics_table=path,
                        identity='transfer_freeze.json',resource='one shared A100'))
    errors=[('objective_import','objective_42.log','runtime path picked earlier transport module; fixed package precedence'),
            ('location_cpu_unit','location.log','CPU normalization tensor in CUDA score; restarted with explicit device'),
            ('single_vs_batched_replay','issue_checks.log','initial replay compared batch one to batch two; matched batch and measured the numerical sensitivity separately'),
            ('fine_initial_padding','fine_e0_unsupported_pad.log','initial GPU padding implementation replaced; tiny-real-fit repeated')]
    for tag,log,reason in errors:
        if (ROOT/log).is_file():
            out.append(dict(run_id=tag,status='invalid_recovered',metrics=None,reason=reason,trace=log))
    for r in out:
        r.setdefault('base_commit',base)
        r.setdefault('data_identity','../reference_error_states/inputs.json or transfer_cache.json for external data')
    (ROOT/'EXPERIMENTS.jsonl').write_text(''.join(json.dumps(r,ensure_ascii=False,allow_nan=False)+'\n' for r in out))
    print(len(out))


if __name__=='__main__':main()
