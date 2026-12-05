"""Diagnose q utility using feature cutoffs learned on training X,q,S only."""
import json
import numpy as np,pandas as pd
from io_mixed import HERE,get,TRANSFER,device,torch
from fit_mixed import probabilities
from score_signed import physical
from aggregate import pair

@torch.no_grad()
def extract(role):
    d=get(role);arr=d['inputs'];rows=[]
    for i in range(0,len(d['rows']),6):
        sl=slice(i,i+6);x,q,s=[arr[k][sl].cuda() for k in ('x','q','s')];m=x.mean(2,keepdim=True);var=(x-m).square().flatten(1).mean(1)+1e-10
        gap=((q-s).square().flatten(1).mean(1)/var).sqrt();rate=x.diff(dim=2).square().flatten(1).mean(1)/var
        er=[]
        for cut in (10,12):
            h=x[:,:,:cut];target=x[:,:,cut:cut+8];er.append(torch.stack([(h[:,:,-1:]-target).square().flatten(1).mean(1),(h.mean(2,keepdim=True)-target).square().flatten(1).mean(1)],1))
        val=torch.stack(er).mean(0);past_last=val[:,0]<val[:,1]
        for rec,a,b,c in zip(d['rows'][sl],gap.cpu().tolist(),rate.cpu().tolist(),past_last.cpu().tolist()):rows.append(dict(role=role,**rec,disagreement=a,relative_change=b,past_last=bool(c)))
    return pd.DataFrame(rows)

def main():
    device();tr=pd.concat([extract(r).assign(sample_weight=lambda d:.5*probabilities(d.to_dict('records'))) for r in ['fit','sim_fit']])
    limits={}
    for key in ('disagreement','relative_change'):
        u=tr.sort_values(key);limits[key]=float(u[key].to_numpy()[np.searchsorted(u.sample_weight.cumsum(),.5)])
    (HERE/'source_activity_thresholds.json').write_text(json.dumps(limits,indent=2)+'\n');hist=['confirm','reserve','foil','settings','paired'];old=pd.concat([extract(r) for r in hist]);allx=pd.concat([tr,old]);allx.to_csv(HERE/'legal_disagreement_windows.csv.gz',index=False)
    p=HERE/'data_rep_development_leads.csv.gz';p=p if p.exists() else HERE/'priority_development_leads.csv.gz';d=pd.read_csv(p);d=d[d.unique_content_in_sequence];
    if p.name.startswith('priority'):d=d[d.arm.str.endswith('_42_1500')]
    d=d[d.arm.str.match(r'^mixed_(signed|xonly|raw)_')];d['family']=d.arm.str.extract(r'^mixed_(signed|xonly|raw)_');t=d.groupby(['phase','domain','file','origin','family']).mse.mean().unstack().reset_index();o=t.merge(old.rename(columns={'role':'phase'}),on=['phase','domain','file','origin'],validate='one_to_one');out=[]
    for key in ['disagreement','relative_change','past_last']:
        o['flag']=o[key]>limits[key] if key in limits else o[key]
        for (phase,domain,flag),g in o.groupby(['phase','domain','flag']):
            z=g.groupby('file')[['signed','xonly','raw']].mean();
            for ref in ['xonly','raw']:out.append(dict(phase=phase,domain=domain,feature=key,high=bool(flag),ref=ref,**pair(z.signed,z[ref])))
    pd.DataFrame(out).to_csv(HERE/'q_utility_within_domain.csv',index=False)
if __name__=='__main__':main()
