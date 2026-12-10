"""Create a portable frozen-input/output registry without storing private raw fields."""
import hashlib
import json
from pathlib import Path
import pandas as pd
from budget_lib import HERE,OLD,ROOT
def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
    paths=[p for p in HERE.iterdir() if p.is_file() and (p.name.startswith('budget_') or p.name.startswith('BUDGET_'))
           and p.suffix not in ('.log',) and p.name not in ('budget_manifest.json','budget_journal.jsonl')]
    inputs=json.loads((OLD/'reference_error_states'/'inputs.json').read_text())
    imported=[ROOT/f'flow_{a}_{v}.pt' for a in ('white','correlated') for v in ('last','extended')]+[
        ROOT/'audit_scalar.pt',ROOT/'flow_null_best.pt',OLD/'residual_joint_law'/'difference.pt',
        OLD/'residual_joint_law'/'law_all.pt',OLD/'reference_error_states'/'inputs.json']
    manifest=dict(base_commit='1db2baf9cbb73a8ef2a44f10b22ae677fec56bf3',
                  target='e=y-v',backbone_trajectories=1,denoising_evaluations=4,
                  cache={role:data['cache'] for role,data in inputs.items() if isinstance(data,dict) and 'cache' in data},
                  imported={str(p.relative_to(OLD)):digest(p) for p in imported},
                  files={p.name:digest(p) for p in sorted(paths)})
    (HERE/'budget_manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    journals=[]
    def add(run,table,metric,value,config,decision):
        journals.append(dict(run_id=run,status='completed',table=table,metric=metric,value=float(value),
            table_sha256=digest(HERE/table),configuration=config,decision=decision,code_and_data='budget_manifest.json'))
    add('source_budget','budget_query_pairs.csv','Q1–3 gain vs own prior percent',12.66816982715817,
        'K32, NFE=1/2/4/8/16; capacity 32/48/72; 2400/4800 and 48-width extensions to 7200',
        'PROCEED source-locked 72/4800; archive 48-width downstream extension')
    add('source_marginal_rank','budget_mechanism_pairs.csv','white Q6 K32 CRPS after scale transplant',.14569,
        'mean, scale, affine, marginal/rank interventions on same 32 members',
        'PIVOT to conditional location and local scale contributions')
    add('source_population_point','budget_locked_risk_pairs.csv','source population point gain percent',2.50572,
        '2 independent K256 means and 8 fresh K32 repetitions',
        'PROCEED same-cost antithetic P sampling')
    add('old_cohort_replication','budget_confirm_pairs.csv','historical full72 seed43 Q1–3 gain vs separable',29.477,
        'frozen 4800, two training seeds, K32, four NFEs and 12+12 previously used files',
        'PROCEED on new files for regional queries; preserve Q6 limitation')
    add('cheap_mean_challenge','budget_location_pairs.csv','source Q1–3 gain vs difference plus axis Gaussian seed42',11.774,
        'two full72 weights, 3 fresh sampling seeds, Gaussian neural centers and direct empirical scalar K32',
        'REFINE with a capacity-matched trained neural center')
    add('point_antithetic','budget_point_pairs.csv','source point gain vs spatial difference seed42',1.680541,
        'two training seeds x 8 sampling seeds per role; iid32 vs 16 plus/minus pairs',
        'ARCHIVE general P superiority claim; PROCEED lower-cost paired sampling')
    add('point_cost','budget_point_k_pairs.csv','source selected K',8,
        'K2/4/8/16/32 pairs at fixed four NFEs with two seeds, max excess MSE 0.5% over K32',
        'retain paired K8 only for point inference')
    (HERE/'budget_journal.jsonl').write_text(''.join(json.dumps(row,ensure_ascii=False)+'\n' for row in journals))
if __name__=='__main__':main()
