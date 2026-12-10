"""Rebuild the run ledger from completed training curves, receipts and immutable source data."""
import json
import hashlib
import pandas as pd
from coupled_model import ROOT
from coupled_results_build import main as summarize


def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()


def main():
    ident=json.loads((ROOT/'COUPLED_IDENTITIES.json').read_text())
    summarize()
    summaries=pd.read_csv(ROOT/'coupled_training_summary.csv')
    records=[]
    for row in summaries.to_dict('records'):
        arm,seed=row['arm'],row['seed']
        key=f'coupled_{arm}_{seed}'
        best=ROOT/f'{key}_best.pt'
        last=ROOT/f'{key}_last.pt'
        if not last.exists():continue
        scores={}
        src=ROOT/'coupled_scores.csv'
        table=pd.read_csv(src)
        cc=table[table.subset=='all'].pivot(index='method',columns='split',values='normalized_crps')
        if f'{arm}_{seed}' in cc.index:
            scores={k:float(v) for k,v in cc.loc[f'{arm}_{seed}'].dropna().items()}
        score='score' in arm
        rec=dict(run_id=key,status='COMPLETE',arm=arm,seed=seed,updated_parameters=71936,stage='E1' if seed==42 else 'E2',
            batch_windows=(4 if score or arm.endswith('matched') else 8),ensemble_per_training_input=(4 if score else 0),
            objective='multi-projection fair CRPS' if score else 'exact standardized NLL',
            risk_only_condition=arm.endswith('risk'),stochastic_coarse_condition=not arm.endswith('static'),
            source_selection='file-equal Q1-3 empirical CRPS over 32 fixed members',
            fit_sha256=ident['frozen_cache']['fit']['sha256'],source_sha256=ident['frozen_cache']['source_selection']['sha256'],
            model_sha256=ident['sha256']['coupled_model.py'],training_script_sha256=ident['sha256']['coupled_score_fit.py' if score else 'coupled_fit.py'],
            best_sha256=sha(best),last_sha256=sha(last),source_score=row['source_best_score'],
            selected_update=row['source_best_step'],optimizer_updates=row['updates'],gpu_elapsed_seconds=row['seconds'],
            metrics_by_original_file=scores,train_log=f'{key}_training.csv',final_head='one triangular transform / member',
            inference_backbone_calls=1,backbone_denoising_evaluations=4,issued_members=32)
        records.append(rec)
    for arm in ('haar','pixels'):
        tiny=json.loads((ROOT/f'coupled_{arm}_e0.json').read_text())
        records.append(dict(run_id=f'E0_{arm}',stage='E0',status='COMPLETE',optimizer_updates=tiny['tiny'][-1][0],arm=arm,
                         initial_nll=tiny['tiny'][0][1],final_nll=tiny['tiny'][-1][1],entry=tiny['identity_physical']))
        early=pd.read_csv(ROOT/'coupled_early_curve.csv')
        subset=early[early.arm==arm]
        records.append(dict(run_id=f'early_{arm}',stage='E0 warmup audit',status='COMPLETE',arm=arm,
            optimizer_updates=int(subset.step.max()),source_score=subset.source_Q123.min(),
            best_step=int(subset.loc[subset.source_Q123.idxmin(),'step']),train_log='coupled_early_curve.csv'))
    with (ROOT/'COUPLED_EXPERIMENTS.jsonl').open('w') as out:
        for r in records:out.write(json.dumps(r,allow_nan=False)+'\n')
    consumed=sum(r['optimizer_updates'] for r in records)
    assert consumed<=45000
    (ROOT/'COUPLED_BUDGET.json').write_text(json.dumps(dict(allocated_optimizer_updates=45000,
        actual_optimizer_updates=consumed,registered_runs=len(records),estimated_remaining=45000-consumed,
        hardware='shared NVIDIA A100-SXM4-80GB',total_training_intervals_seconds=summaries.seconds.sum(),
        timing_note='Overlapping wall intervals under shared load; not exclusive GPU hours.'),indent=2))


if __name__=='__main__':main()
