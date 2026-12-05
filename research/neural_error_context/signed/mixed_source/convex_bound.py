"""Offline sharp physical MSE floor for any per-coordinate convex mix of fixed issued fields."""
import numpy as np,pandas as pd
from io_mixed import HERE,get,TRANSFER,device,torch
from history import experts
from aggregate import pair
@torch.inference_mode()
def main():
    device();out=[];roles=['source_selection','sim_validation','confirm','reserve','foil','settings','paired']
    for role in roles:
        inp=get(role);arr=inp['inputs']
        for i in range(0,len(inp['rows']),5):
            sl=slice(i,i+5);x,y,q,h,e,s=[arr[k][sl].cuda() for k in ['x','y','q','h','e','s']];base=torch.stack([q,h,e,s],2)
            cheap=experts(x,20);pool=torch.cat((base,cheap),2)
            for name,d in [('qHES',base),('qHES_plus_six',pool)]:
                lo=d.amin(2);hi=d.amax(2);oracle=torch.minimum(hi,torch.maximum(lo,y));mse=(oracle-y).square().mean((1,3,4));outside=((y<lo)|(y>hi)).float().mean((1,3,4));v=torch.stack((mse,outside),-1).cpu().tolist()
                for row,val in zip(inp['rows'][sl],v):out.extend(dict(**row,role=role,library=name,lead=t+1,mse=h0[0],target_outside=h0[1]) for t,h0 in enumerate(val))
    data=pd.DataFrame(out);data.to_csv(HERE/'hindsight_convex_bound_leads.csv.gz',index=False)
    line=pd.read_csv(TRANSFER/'field_file_lineage.csv').rename(columns={'phase':'role','split':'domain'});data=data.merge(line[['role','domain','file','unique_content_in_sequence']],on=['role','domain','file'],how='left',validate='many_to_one');data['unique_content_in_sequence']=data.unique_content_in_sequence.fillna(True);bounds=data[data.unique_content_in_sequence].groupby(['role','domain','file','library']).mse.mean().unstack()
    p=HERE/'data_rep_development_leads.csv.gz';p=p if p.exists() else HERE/'priority_development_leads.csv.gz';pred=pd.read_csv(p);pred=pred[pred.unique_content_in_sequence & pred.arm.str.match(r'^mixed_signed_\d+_1500$')].rename(columns={'phase':'role'});fields=pred.groupby(['role','domain','file']).mse.mean().rename('prediction')
    src=[]
    for ck in HERE.glob('mixed_signed_*_1500_source.csv'):src.append(pd.read_csv(ck));
    scores=pd.concat(src).groupby(['role','domain','file']).mse.mean().rename('prediction');joined=bounds.join(pd.concat([fields,scores]),how='inner');joined.to_csv(HERE/'oracle_bound_files.csv');summary=[]
    for (r,d),block in joined.reset_index().groupby(['role','domain']):
        for lib in ['qHES','qHES_plus_six']:
            a=block.set_index('file');summary.append(dict(role=r,domain=d,library=lib,**pair(a.prediction,a[lib])))
    pd.DataFrame(summary).to_csv(HERE/'oracle_bound_pairs.csv',index=False)
if __name__=='__main__':main()
