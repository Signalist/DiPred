"""Privileged diagnostic of the best additional coefficient after orthogonalizing native amplitude."""
import json
import pandas as pd
import torch
from read_covariance import HERE, load

MODES={'physical_relation':1,'stage_relation':2,'shuffled_relation':3}
ROLES=('source_selection','sim_validation')

def oracle(g,b):
    action=b/g.clamp_min(1e-20)
    beta=action.clamp(-1,1)
    return 2*beta*b-beta.square()*g

def run():
    base=json.loads((HERE/'readout.json').read_text())['actions']['native']
    ab=torch.tensor(base).repeat_interleave(5,0)[:,0]
    rows=[]
    for role in ROLES:
        meta,q,_=load(role)
        for group in (1,5,20):
            n=len(meta)
            gram=q['gram'].reshape(n,32,20//group,group,4,4).mean(3).double()
            align=q['align'].reshape(n,32,20//group,group,4).mean(3).double()
            e0=(q['base']+ab.square()*q['gram'][...,0,0]-2*ab*q['align'][...,0]).mean((1,2))
            for mode,col in MODES.items():
                k=gram[...,0,col]/gram[...,0,0].clamp_min(1e-20)
                go=(gram[...,col,col]-k*gram[...,0,col]).clamp_min(0)
                orth=align[...,col]-k*align[...,0]
                op=oracle(go,orth).mean((1,2))
                for j,row in meta.iterrows():
                    rows.append(dict(row,group_frames=group,model=mode,baseline_native_module=float(e0[j]),
                                     privileged_gain=float(op[j]),orthogonal_power=float(go[j].mean()),
                                     orthogonal_abs_alignment=float(orth[j].abs().mean())))
    data=pd.DataFrame(rows)
    data.to_csv(HERE/'oracle_windows.csv.gz',index=False)
    keys=['role','domain','group_frames','model']
    cols=['baseline_native_module','privileged_gain','orthogonal_power','orthogonal_abs_alignment']
    f=data.groupby(keys+['file'])[cols].mean().groupby(level=keys).mean()
    f['privileged_gain_pct']=100*f.privileged_gain/f.baseline_native_module
    f.to_csv(HERE/'oracle_summary.csv')
    print(len(data),flush=True)
if __name__=='__main__':run()
