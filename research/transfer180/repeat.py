"""One independent refit per objective after model selection; never used to change deployment."""
from .score import *

def run():
    lock=load(HERE/'protocol/deploy.json')
    result=[]
    for task in 'AB':
        name=lock[task]['examined'];row=lock[task]['arms'][name];spec=row['spec'];seed=42
        folder=CACHE/'repeat'/task/str(seed)
        if spec.get('compact'):
            from .compact import fit_compact
            fit_compact(seed,spec,folder)
        elif spec.get('nested'):
            from .nested import fit_rates
            fit_rates(seed,spec,folder)
        else:train(task,spec,seed,folder)
        check=evaluate_one(task,'dev',name,spec,seed,folder/'dev',folder/'model.pt')
        original=load(RESULTS/'trials'/task/name/str(seed)/'score.json')
        learned=torch.load(folder/'model.pt',map_location='cpu')
        published=torch.load(HERE/row['checkpoints'][str(seed)]['path'],map_location='cpu')
        diffs={k:float((learned[k]-published[k]).abs().max()) for k in learned}
        result.append(dict(task=task,arm=name,seed=seed,max_tensor_abs_difference=diffs,
             physical_domain_ratio={d:check['domain'][d]/original['domain'][d] for d in DOMAINS},
             all_score_positions_match=check['metrics']==original['metrics'],
             normalization_and_protocol=digest(HERE/'protocol/freeze.json')))
    save(RESULTS/'retraining.json',result)
if __name__=='__main__':run()
