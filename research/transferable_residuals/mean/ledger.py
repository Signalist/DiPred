import hashlib
import json
from pathlib import Path
import pandas as pd
from mean_model import HERE,torch
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
    base=HERE.parents[1]
    old=['reference_error_states/inputs.json','residual_state_20x20/results/cache.json','residual_joint_law/law_all.pt',
         'residual_joint_law/difference.pt','full_field_context/risk_Lwide_42.pt','residual_state_20x20/weights/direct_long_42_best.pt',
         'residual_campaign/budget_correlated_72_full_4800.pt','residual_campaign/budget_correlated_72_full_seed43_4800.pt',
         'residual_campaign/wide_confirmation/budget_correlated_72_full_seed44_4800.pt']
    weights={f'{a}_{s}':digest(HERE/(f'{a}_{s}_2250.pt' if (HERE/f'{a}_{s}_2250.pt').exists() else f'{a}_{s}_selected.pt'))
             for a in ['standard','standard_noscale','cf_var','biv'] for s in [42,43,44]}
    artifacts=[p for p in HERE.rglob('*') if p.is_file() and p.suffix in ('.py','.sh','.gz','.csv','.md','.png','.pt','.jsonl','.json')
               and p.name!='evidence_manifest.json']
    inputs=json.loads((base/'reference_error_states'/'inputs.json').read_text())
    out=dict(base_commit='3e02c4bb65f3f0db9cd9f2c3e24b0f3f37ea9c07',
        scales='physical m=.02·network except explicitly s-weighted output; source error target y−v',
        torch=torch.__version__,gpu=torch.cuda.get_device_name(0),CUDA=torch.version.cuda,
        fit=inputs['fit']['cache'],source=inputs['source_selection']['cache'],frozen_candidate_weights=weights,
        dependencies={p:digest(base/p) for p in old},
        references={'BIV':'https://arxiv.org/abs/2107.04497','beta_NLL':'https://arxiv.org/abs/2203.09168'},
        evidence={str(p.relative_to(HERE)):digest(p) for p in sorted(artifacts)})
    (HERE/'evidence_manifest.json').write_text(json.dumps(out,indent=2)+'\n')
if __name__=='__main__':main()
