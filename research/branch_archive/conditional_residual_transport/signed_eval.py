"""Evaluate held-out windows after freezing weights and step selection on source."""
import argparse
import numpy as np
import pandas as pd
import torch
from common import load,ROOT as REFERENCE,UNIT
from fit_state import device
from point import Local,ROOT as JOINT
from evaluate import metrics
from scales import energies,BANDS
from signed_point import ROOT,load_point
from signed_train import Pairs,signed_targets


def swapped_context(z,rows):
    # Whole, physically observed 20-frame history from another nonoverlapping origin.
    h=z[:,2:42]
    rms=h.square().mean((1,2,3)).sqrt().clamp_min(1e-12)
    parent=[]
    for k,r in enumerate(rows):
        options=[j for j,s in enumerate(rows) if r['file']==s['file'] and abs(r['origin']-s['origin'])>=40]
        parent.append(min(options,key=lambda j:abs((rms[k]/rms[j]).log().item())))
    other=z.clone()
    other[:,:42]=z[parent,:42]
    mean_shift=(z[:,:2]-other[:,:2])*.1/UNIT
    ref=other[:,42:82].reshape(len(z),2,20,32,64)
    ref.add_(mean_shift[:,:,None])
    # v and b kept fixed despite re-expression relative to new historical mean.
    torch.testing.assert_close(z[:,42:82].reshape_as(ref)*UNIT+.1*z[:,:2,None],
                               ref*UNIT+.1*other[:,:2,None],rtol=1e-5,atol=2e-8)
    return other,rms[parent]/rms

@torch.inference_mode()
def evaluate(seed):
    device()
    models={a:load_point(a,seed) for a in ('plain','contrast')}
    diff=Local('difference').cuda().eval()
    diff.load_state_dict(torch.load(JOINT/'difference.pt',map_location='cuda')['weights'])
    rows=[]
    bands=[]
    ranks=[]
    for role in ('source_selection','development','historical'):
        data=load(role)
        z,e=data['z'].cuda(),data['e'].cuda()
        pairs=Pairs(e,data['rows'])
        wrong,ratio=swapped_context(z,data['rows'])
        reverse=z.clone()
        reverse[:,2:42]=z[:,2:42].reshape(len(z),2,20,32,64).flip(2).reshape(len(z),40,32,64)
        for start in range(0,len(z),8):
            ids=slice(start,start+8)
            err=e[ids]
            v=data['base'][ids].cuda()
            y=v+err
            info=[dict(split=role,**r) for r in data['rows'][ids]]
            preds={'difference':diff(z[ids])}
            for a,net in models.items():
                q=net.encode(z[ids])
                d=net.decode(q)
                preds[a]=d
                q_wrong=net.encode(wrong[ids])
                preds[a+'_swap']=net.decode(q_wrong)
                q_reverse=net.encode(reverse[ids])
                preds[a+'_reverse_history']=net.decode(q_reverse)
                for label,token in [('matched',q),('swap_history',q_wrong),('reverse_history',q_reverse),
                                    ('reverse_negative',q),('physical_output',signed_targets(d)[0].permute(0,1,4,2,3))]:
                    loss,hit=pairs.stats(token,ids,bywindow=True,reverse=label=='reverse_negative')
                    cons=pairs.valid[ids]
                    cnt=cons.sum((1,2,3)).clamp_min(1)
                    sim=pairs.sim[ids]
                    ambiguity=((sim>.8)*cons).sum((1,2,3))/cnt
                    retention=cons.float().mean((1,2,3))
                    # Reversing negative lead invalidates the original target-energy match.
                    for r,result in zip(info,torch.stack([hit,loss,retention,ambiguity,ratio[ids]],1).cpu().numpy()):
                        ranks.append(dict(**r,arm=a,seed=seed,change=label,
                            **dict(zip(['hit','weighted_logistic','fraction_kept','ambiguous_cos08','swap_rms_ratio'],result))))
            for a,d in preds.items():
                met,lead=metrics(v+d,y,v)
                for r,val in zip(info,torch.stack(list(met.values()),1).cpu().numpy()):
                    rows.append(dict(**r,arm=a,seed=seed,**dict(zip(met,val))))
                if a in ('plain','contrast','difference'):
                    scored=energies(err,d)
                    net_error=(err-d).square().mean((1,3,4))
                    recon=(scored[:,:,:,0]+scored[:,:,:,1]-2*scored[:,:,:,2]).sum(-1).float()
                    torch.testing.assert_close(recon,net_error,atol=1e-9,rtol=1e-5)
                    for r,seq in zip(info,scored.cpu().numpy()):
                        for t,frame in enumerate(seq):
                            for band,(base,powr,dot) in zip(BANDS,frame):
                                bands.append(dict(**r,arm=a,seed=seed,lead=t+1,band=band,base=base,power=powr,dot=dot,net=2*dot-powr))
    wins=pd.DataFrame(rows)
    ranks=pd.DataFrame(ranks)
    wins.to_csv(ROOT/f'signed_windows_{seed}.csv.gz',index=False)
    ranks.to_csv(ROOT/f'signed_match_{seed}.csv.gz',index=False)
    pd.DataFrame(bands).to_csv(ROOT/f'signed_bands_{seed}.csv.gz',index=False)
    old=pd.read_csv(REFERENCE/'windows.csv.gz')
    old=old[old.arm.isin(['native','simple','linear','strong'])]
    idx=['split','file','origin']
    assert set(map(tuple,wins[idx].values))==set(map(tuple,old[idx].values))
    combined=pd.concat([old,wins],ignore_index=True)
    metrics_list=['mse','first','early','late','mean_field','within','lag1','lag4','fluct_corr','pred_fluct']
    files=combined.groupby(['split','arm','file'])[metrics_list].mean().reset_index()
    files.to_csv(ROOT/f'signed_files_{seed}.csv',index=False)
    table=files.groupby(['split','arm'])[metrics_list].mean()
    table.to_csv(ROOT/f'signed_summary_{seed}.csv')
    out=[]
    for role,group in files.groupby('split'):
        for metric in ('mse','early','late','mean_field','within'):
            frame=group.pivot(index='file',columns='arm',values=metric)
            ix=np.random.default_rng(4073).integers(len(frame),size=(5000,len(frame)))
            for arm in ('plain','contrast'):
                for ref in ('native','simple','linear','strong','difference','plain'):
                    if arm==ref:continue
                    x,y=frame[arm].to_numpy(),frame[ref].to_numpy()
                    boot=100*(1-x[ix].mean(1)/y[ix].mean(1))
                    lo,hi=np.quantile(boot,[.025,.975])
                    out.append(dict(split=role,arm=arm,seed=seed,reference=ref,metric=metric,gain=100*(1-x.mean()/y.mean()),lo=lo,hi=hi,wins=(x<y).sum(),files=len(frame)))
    pd.DataFrame(out).to_csv(ROOT/f'signed_paired_{seed}.csv',index=False)
    rank_table=ranks.groupby(['split','arm','change','file'])[['hit','weighted_logistic','fraction_kept','ambiguous_cos08','swap_rms_ratio']].mean().groupby(['split','arm','change']).mean()
    rank_table.to_csv(ROOT/f'signed_match_summary_{seed}.csv')
    print(table.mse.unstack()*1e6,flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--seed',type=int,default=42)
    evaluate(p.parse_args().seed)
