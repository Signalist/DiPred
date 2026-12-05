"""Cheap supervised field-center rebuttal, with equal K and repeated issuance noise."""
import json
import pandas as pd
from budget_lib import HERE,ROOT,WidthVelocity,torch,restored,draw
from budget_scores import generator
from budget_summary import calc
from fit_state import device
from common import load
from law import Law
from point import Local,ROOT as JOINT
from queries import query,proxy
from scoring import empirical_crps

@torch.inference_mode()
def main():
    device()
    width=json.loads((HERE/'budget_freeze.json').read_text())['width']
    a=restored('correlated',width,'full',4800)
    b=WidthVelocity(width).cuda().eval()
    b.load_state_dict(torch.load(HERE/f'budget_correlated_{width}_full_seed43_4800.pt',map_location='cuda')['weights'])
    diff=Local('difference').cuda().eval()
    diff.load_state_dict(torch.load(JOINT/'difference.pt',map_location='cuda')['weights'])
    laws={arm:Law(arm) for arm in ('separable','joint')}
    stat=torch.load(ROOT/'audit_scalar.pt',map_location='cuda')
    cdf=stat['scalar_cdf'].T.contiguous()
    values=stat['scalar_values'].T.contiguous()
    records=[]
    for role in ('source_selection','development','historical'):
        data=load(role)
        for j in range(0,len(data['rows']),2):
            sl=slice(j,j+2)
            z,e=data['z'][sl].cuda(),data['e'][sl].cuda()
            meta=data['rows'][sl]
            s=laws['separable'].scale(z)
            t=query(e)
            center=diff(z)
            for rep in range(3):
                seed=981004+100*j+rep
                issued={}
                for tag,prior in laws.items():
                    noise=prior.sample(s,32,generator(seed))
                    issued[tag]=query(noise)
                    issued['difference_'+tag]=query(noise+center)
                    if tag=='separable':
                        issued['full72_42']=query(draw(a,z,s,noise,4))
                        issued['full72_43']=query(draw(b,z,s,noise,4))
                u=torch.rand(6,len(z)*32,device=z.device,generator=generator(seed+562))
                ix=torch.searchsorted(cdf,u).clamp_max(cdf.shape[1]-1)
                issued['direct_scalar']=values.gather(1,ix).T.reshape(32,len(z),6)*proxy(s)
                for label,qs in issued.items():
                    crps=empirical_crps(qs,t)
                    abs_error=(qs-t).abs().mean(0)
                    fair=abs_error-(abs_error-crps)*32/31
                    arr=torch.stack([crps/stat['query_unit'],fair/stat['query_unit']],-1).cpu().tolist()
                    for row,qscores in zip(meta,arr):
                        for k,(emp,unb) in enumerate(qscores):
                            records.append(dict(role=role,**row,model=label,rep=rep,query=k+1,ncrps=emp,fair=unb))
        print(role,flush=True)
    tab=pd.DataFrame(records)
    tab.to_csv(HERE/'budget_location_queries.csv.gz',index=False)
    rows=[]
    for role,g in tab.groupby('role'):
        for sub,inds in [('selection',[1,2,3]),('transfer',[4,5,6]),('all',[1,2,3,4,5,6]),('peak',[6])]:
            by=g[g['query'].isin(inds)].groupby(['model','file'])[['ncrps','fair']].mean()
            for metric in ['ncrps','fair']:
                for model in ('full72_42','full72_43','difference_separable','difference_joint'):
                    for ref in ('separable','joint','difference_separable','difference_joint','direct_scalar'):
                        if ref!=model:
                            rows.append(dict(role=role,subset=sub,metric=metric,model=model,reference=ref,
                                  **calc(by.loc[(ref,slice(None)),metric].droplevel(0),by.loc[(model,slice(None)),metric].droplevel(0))))
    pd.DataFrame(rows).to_csv(HERE/'budget_location_pairs.csv',index=False)
if __name__=='__main__':main()
