"""Evaluate the already-frozen original head on the numerical source validation only."""
import json,pandas as pd
from io_mixed import HERE,get,device,torch
from fit_mixed import todev,assess,probabilities
from issue_mixed import restore_mixed
@torch.no_grad()
def main():
    device();cache={}
    for role in ['source_selection','sim_validation']:
        data=get(role);cache[role]=(todev(data),data['rows'])
    reg='original_freeze.json';tags=json.loads((HERE/reg).read_text())['models'];outs=[]
    for tag in tags:
        m=restore_mixed(tag,reg);_,_,recs=assess(m,cache,list(cache));outs.extend(dict(tag=tag,**v) for v in recs)
    d=pd.DataFrame(outs);d.to_csv(HERE/'original_cross_windows.csv.gz',index=False);g=d.groupby(['role','domain','tag','file']).mean(numeric_only=True).groupby(level=[0,1,2]).mean();g.to_csv(HERE/'original_cross_scores.csv');print(g.query("tag=='original_signed_42_1500'")[["mse","q","h","empirical","spectral","q_weight"]].to_string(),flush=True)
if __name__=='__main__':main()
