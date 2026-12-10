"""Source-only legal-input checks, full-vs-history scoring, and retained variance measures."""
import json
import numpy as np
import pandas as pd
import torch
from core import HERE,SCOPE,history_slots,HistoryBank,FixedHistory,representation,physical,file_hash
from fit_state import device
from train_controls import data
from issue_matched import MatchedAffineIssue
from issue_fixed import FixedHead
from seven_bank import ROLES
from dataset_v5 import iterdata

@torch.inference_mode()
def evaluate():
    seeds=(42,7,109)
    hh={s:FixedHistory(s) for s in seeds};hc=hh[42].center
    fc=MatchedAffineIssue();full={s:FixedHead('signed',s) for s in seeds}
    rawcheck=[];measures=[];spreads=[]
    for role in ROLES[2:]:
        d=data(role)
        for i in range(0,len(d['rows']),8):
            sl=slice(i,i+8);x,h,y=[d[k][sl].cuda() for k in ('x','bank','y')]
            legal=history_slots(h);f,p,_=representation(x,legal,'full');u,v,_=representation(x,h,'full')
            c0=hc(x,legal);cf=fc.from_fields(x,h);out={'history_center':c0,'full_center':cf}
            if i==0:
                online=HistoryBank()(x)
                dirty=h.clone();dirty[:,:,[0,3,4,6]]=float('nan')
                off=hh[42].from_bank(x,h);dirty_pred=hh[42].from_bank(x,dirty);on=hh[42](x)
                cp=torch.load(HERE/'signed_42_1200.pt',map_location='cpu')
                assert cp['center_sha']==file_hash(HERE/'affine_matched_42_1200.pt')
                assert torch.equal(off,dirty_pred)
                err=(online-legal).abs().max().item();reissue=(on-off).abs().max().item()
                actual,_=next(iter(iterdata(role)));n=len(actual['x'])
                xb=x[:n];stored=legal[:n];xb2=xb.clone();xb2[1:]=torch.randn_like(xb2[1:])
                canon=HistoryBank()(xb)
                canonical=(canon-stored).abs().max().item()
                canonical_output=(hh[42](xb)-hh[42].from_bank(xb,stored)).abs().max().item()
                peer=(canon[0]-HistoryBank()(xb2)[0]).abs().max().item()
                assert canonical<8e-6 and canonical_output<8e-6 and peer==0,(canonical,canonical_output,peer)
                rawcheck.append(dict(role=role,archived_natural_batch=n,natural_bank_max_error=canonical,natural_output_max_error=canonical_output,same_shape_altered_peers_max_error=peer,regroup8_bank_absolute_max_error=err,regroup8_reissue_absolute_max_error=reissue,nan_counterfactual_equal=True,pair0=(p[...,7,:]-p[...,9,:]).abs().max().item(),pair1=(p[...,8,:]-p[...,10,:]).abs().max().item(),pair2=(p[...,11,:]-p[...,13,:]).abs().max().item(),pair3=(p[...,12,:]-p[...,14,:]).abs().max().item()))
            for s in seeds:
                out[f'history_signed_{s}']=c0+physical((hh[s].increment(f)[...,None]*p[...,7:,:]).sum(-2))
                out[f'full_signed_{s}']=full[s].from_features(cf,u,v)
            for k,z in out.items():
                e=z-y;mean=e.mean(2,True);lead=e.square().mean((1,3,4));base=c0 if k.startswith('history') else cf
                delta=z-base;res=y-base
                agg=lambda a:a.flatten(1).mean(1)
                vals=torch.stack([lead.mean(1),lead[:,0],lead[:,:5].mean(1),lead[:,-5:].mean(1),agg(mean.square()),agg((e-mean).square()),agg((e[:,:,1:]-e[:,:,:-1]).square()),agg((e[:,:,4:]-e[:,:,:-4]).square()),agg(delta*res),agg(delta.square()),delta.flatten(1).var(1,unbiased=False),z.flatten(1).var(1,unbiased=False)],1).cpu().numpy()
                for j,(m,values) in enumerate(zip(d['rows'][sl],vals)):
                    measures.append(dict(**m,role=role,arm=k,**dict(zip(['mse','first','early','late','mean_field','dynamic','lag1','lag4','dot','energy','increment_variance','whole_field_variance'],values)),**dict(zip([f't{i:02}' for i in range(1,21)],lead[j].cpu().numpy()))))
            for label in ('history','full'):
                z=torch.stack([out[f'{label}_signed_{s}'] for s in seeds])
                vari=z.var(0,unbiased=True).flatten(1).mean(1).cpu().tolist()
                for m,va in zip(d['rows'][sl],vari):spreads.append(dict(**m,role=role,bank=label,forecast_variance_across_three_head_seeds=va))
    t=pd.DataFrame(measures);t.to_csv(HERE/'source_windows.csv.gz',index=False)
    metrics=['mse','first','early','late','mean_field','dynamic','lag1','lag4','dot','energy','increment_variance','whole_field_variance']
    per=t.groupby(['role','domain','arm','file'])[metrics].mean()
    per.to_csv(HERE/'source_files.csv')
    per.groupby(['role','domain','arm']).mean().to_csv(HERE/'source_absolute.csv')
    per.groupby(['role','domain','arm']).var(ddof=1).add_suffix('_variance_over_files').to_csv(HERE/'source_interfile_variance.csv')
    pd.DataFrame(spreads).to_csv(HERE/'seed_spread.csv.gz',index=False)
    (HERE/'input_checks.json').write_text(json.dumps(rawcheck,indent=2)+'\n')
    freeze={p.name:file_hash(p) for p in [HERE/'affine_matched_42_1200.pt',*(HERE/f'signed_{s}_1200.pt' for s in seeds),HERE/'core.py',HERE/'fit_history.py',HERE/'center_scale.json',HERE/'increment_scale.json',SCOPE/'fixed_center/train_fixed.py',SCOPE/'dynamics/network.py',SCOPE/'dynamics/local_law.py',SCOPE/'dynamics/scope_issue.py',SCOPE/'controls/stack_heads.py',SCOPE/'controls/affine_stack.py',SCOPE/'controls/matched_affine.py',SCOPE/'controls/all_control_lock.json']}
    (HERE/'source_freeze.json').write_text(json.dumps(freeze,indent=2)+'\n')
if __name__=='__main__':device();torch.set_num_threads(1);evaluate()
