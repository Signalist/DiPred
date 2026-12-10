"""Select only on formal source splits; decide whether to replicate on more training seeds."""
import argparse,json,hashlib
import pandas as pd,numpy as np
from io_mixed import HERE,torch,get,device
from fit_mixed import assess,todev,probabilities
from issue_mixed import make_model

ARMS=['signed','raw','generic','xonly','blend','mispair','square']
def load_tag(tag):
    path=HERE/(tag+'.pt');ck=torch.load(path,map_location='cpu');d=pd.read_csv(HERE/(tag+'_curve.csv'));assert d['update'].max()==ck['steps'];n=make_model(ck['arm']).cuda().eval().requires_grad_(False);n.load_state_dict(ck['weights']);return n,dict(tag=tag,filename=path.name,sha256=hashlib.sha256(path.read_bytes()).hexdigest(),arm=ck['arm'],mixture=ck['mixture'],seed=ck['seed'],update=ck['update'],training_budget=ck['steps'],selected_scores=ck['scores'])
def main(stage):
    device();roles=['source_selection','sim_validation'];cache={}
    for r in roles:
        data=get(r);cache[r]=(todev(data),data['rows'])
    tags=[f'{mix}_{a}_42_1500' for mix in ['original','mixed'] for a in ARMS]
    if stage in ('rep','data_rep'):
        initial=json.loads((HERE/'first_freeze.json').read_text())
        if stage=='rep':assert initial['advance']
        tags += [f'mixed_{a}_{seed}_1500' for seed in [7,109] for a in ['signed','generic','raw','blend','xonly']]
        if stage=='data_rep':tags += [f'original_signed_{seed}_1500' for seed in (7,109)]
    models={};allrows=[];scores=[]
    for t in tags:
        n,ent=load_tag(t);criterion,parts,rec=assess(n,cache,roles);ent['common_source_scores']=parts;ent['common_criterion']=criterion;models[t]=ent
        allrows.extend(dict(tag=t,**row) for row in rec);scores.append(dict(tag=t,**parts,criterion=criterion))
    df=pd.DataFrame(scores).set_index('tag');mixed=df.loc['mixed_signed_42_1500'];regret=1-mixed/df.loc['original_signed_42_1500'];gains=1-mixed/df.loc[['mixed_generic_42_1500','mixed_raw_42_1500']].min();go=regret.criterion>=.02 and gains[roles].max()>=.01 and gains[roles].min()>=-.02
    registry=dict(models=models,candidate='mixed_signed_42_1500',advance=bool(go),common_criterion='equal side/domain/file physical MSE',data_effect=regret.to_dict(),matched_effect=gains.to_dict(),allowed_panels=['confirm','reserve','foil','settings','paired'])
    p=HERE/(stage+'_freeze.json')
    if p.exists() and json.loads(p.read_text())!=registry:raise ValueError('source freeze changed')
    p.write_text(json.dumps(registry,indent=2)+'\n');df.to_csv(HERE/(stage+'_source_summary.csv'));pd.DataFrame(allrows).to_csv(HERE/(stage+'_source_windows.csv.gz'),index=False);print(df.mul(1e6).round(2),flush=True);print('go',go,flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['first','rep','data_rep'],default='first',nargs='?');main(p.parse_args().stage)
