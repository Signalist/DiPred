"""All twenty predicted steps, physical errors and fluctuations, always on the two authorized source splits."""
import json,pandas as pd,torch
from shadow_data import HERE,V5,ROLES,get,device
from train_shadow import NAMES
from physical_metrics import rows as physical
from shadow_net import Shadow
from active_history import ActiveHistory
@torch.inference_mode()
def main():
    device();out=[]
    for center,folder in [('fforma6',HERE),('strong',HERE/'strong')]:
        if center=='strong':
            from strong_anchor import load
        else:load=get
        meta=json.loads((folder/'freeze.json').read_text());nets={}
        for tag in meta['models']:
            ck=torch.load(folder/(tag+'.pt'));net=(ActiveHistory if ck['arm']=='history_active' else Shadow)(ck['arm']).cuda().eval();net.load_state_dict(ck['weights']);nets[tag]=net
        for role in ROLES[2:]:
            d=load(role);arr=d['arrays'];rows=d['rows']
            for i in range(0,len(rows),5):
                sl=slice(i,i+5);x,b,f,g,h,y=[arr[k][sl].cuda() for k in NAMES];rs=[dict(role=role,**r) for r in rows[sl]]
                for tag,net in nets.items():out.extend(physical(rs,center+'_'+tag,net(x,b,f,g,h),y,h))
    df=pd.DataFrame(out);df.to_csv(HERE/'physical_leads.csv.gz',index=False);df.groupby(['role','domain','arm','file']).mean(numeric_only=True).groupby(level=[0,1,2]).mean().to_csv(HERE/'dynamics_domains.csv')
if __name__=='__main__':main()
