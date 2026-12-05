"""Actual source and pre-opened cohort effects of removing q or mispairing support at fixed weights."""
import argparse,json
import numpy as np,pandas as pd
from io_mixed import HERE,device,torch,get
from fit_mixed import bundle,todev
from issue_mixed import restore_mixed

@torch.no_grad()
def main(stage):
    device();reg=stage+'_freeze.json';lock=json.loads((HERE/reg).read_text());nets={k:restore_mixed(k,reg) for k in ['mixed_signed_42_1500','original_signed_42_1500','mixed_xonly_42_1500']};records=[];ranks=[]
    for role in ['source_selection','sim_validation',*lock['allowed_panels']]:
        obj=get(role);arr=todev(obj);meta=pd.DataFrame(obj['rows']);dist=(arr['x']-arr['x'].mean(2,keepdim=True)).square().flatten(1).mean(1).clamp_min(1e-15).log().cpu().numpy();donors=[]
        for i,r in meta.iterrows():
            near=(meta.file!=r.file)&(meta.domain==r.domain)&(meta.rate==r.rate);strict=near&(meta.group==r.group);ids=np.flatnonzero((strict if strict.any() else near).to_numpy());assert len(ids);donors.append(ids[np.argmin(np.abs(dist[ids]-dist[i]))])
        for i in range(0,len(meta),5):
            sl=slice(i,i+5);x,q,h,e,s,y=bundle(arr,sl);others=donors[sl];center=x.mean(2,keepdim=True);foreign=(arr['q'][others]-arr['x'][others].mean(2,keepdim=True)).flip(2);issued=q-center
            alt=center+foreign*(issued.square().mean(2,keepdim=True)/(foreign.square().mean(2,keepdim=True)+1.e-20)).sqrt();best=torch.stack([(v-y).square().flatten(1).mean(1) for v in [q,h,e,s]],1);tags=['q','H','E','S'];gap=(q-s).square().flatten(1).mean(1)
            for j,row in enumerate(obj['rows'][sl]):ranks.append(dict(role=role,**row,winner=tags[int(best[j].argmin())],q=float(best[j,0]),h=float(best[j,1]),e=float(best[j,2]),s=float(best[j,3]),gap=float(gap[j]),history_activity=float(dist[i+j])))
            for tag,net in nets.items():
                true_arm=net.arm
                for action in ['actual','replace_q_by_S','equal_RMS_wrong_phase','mispair_support']:
                    if true_arm=='xonly' and action!='actual':continue
                    ref={'actual':q,'mispair_support':q,'replace_q_by_S':s,'equal_RMS_wrong_phase':alt}[action];net.arm='mispair' if action=='mispair_support' else true_arm
                    p,c,f,g,z=net(x,ref,h,e,s,True);per=torch.stack([(p-y).square().flatten(1).mean(1),g[:,:,:,0].flatten(1).mean(1),f.square().flatten(1).mean(1),((y-c)*f).flatten(1).mean(1)],1)
                    for row,v in zip(obj['rows'][sl],per.cpu().tolist()):records.append(dict(role=role,**row,action=action,tag=tag,mse=v[0],q_weight=v[1],field_energy=v[2],field_dot=v[3]))
                net.arm=true_arm
    pd.DataFrame(records).to_csv(HERE/(stage+'_intervention_windows.csv.gz'),index=False);tab=pd.DataFrame(ranks);tab.to_csv(HERE/(stage+'_reference_ranks.csv.gz'),index=False)
    pd.DataFrame(records).groupby(['role','domain','tag','action','file']).mean(numeric_only=True).groupby(level=[0,1,2,3]).mean().to_csv(HERE/(stage+'_intervention_scores.csv'))
if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('stage',nargs='?',default='first');main(parser.parse_args().stage)
