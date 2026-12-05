"""Paired source validation of matched neural readouts and isolated partial regressions."""
import argparse,json
import numpy as np
import pandas as pd
import torch
from decoder_probe import ROOT,ARMS,Readout,prep,groups,donor,get,contrast,SpectralIssue,STUDY,SOURCEMAN,Biv
from state_data import file_hash
from fit_state import device,load_split
from common import load
from evaluate import metrics

class DecoderIssue:
    def __init__(self,arm,seed=42,tag=''):
        if arm.endswith('mismatch'):raise ValueError('Mismatch is an evaluation control requiring another trajectory.')
        self.arm=arm;self.net=Readout(arm).cuda().eval()
        self.net.load_state_dict(torch.load(ROOT/f'dec_{arm}_{seed}{tag}.pt',map_location='cuda')['weights'])
        self.history=SpectralIssue('x_only',42,'orig');self.ref=None if arm.startswith('x_') else Biv()
    @torch.inference_mode()
    def __call__(self,x,b,v,issued_features):
        s=self.history(x,b,v)
        q=s if self.arm.startswith('x_') else self.ref(x,b,v)
        c=contrast(issued_features).half().float() if self.arm.endswith('internal') else x.new_zeros(len(x),4,20,*x.shape[-2:])
        return self.net(x,b,v,q,s,c)

@torch.inference_mode()
def run(final):
    device();d=prep('source_selection');ix=np.arange(len(d['rows']));banks=groups(d['rows'])
    ci=donor(banks,ix,np.random.default_rng(6721));out=[];leads=[];identity={};budget=0
    for p in sorted(ROOT.glob('dec_*.pt')):
        ck=torch.load(p,map_location='cuda');arm=ck['arm'];seed=ck['seed'];m=Readout(arm).cuda().eval();m.load_state_dict(ck['weights'])
        log=pd.read_csv(p.with_suffix('.csv'))
        if log.step.iloc[-1]!=ck['budget']:continue
        identity[p.name]=dict(weights=file_hash(p),step=ck['step'],budget=ck['budget'],mse=ck['validation'][0],end=log.validation.iloc[-1],params=sum(v.numel() for v in m.parameters()))
        budget+=ck['budget']
        for mode in (['as_trained','mismatch_weights'] if arm.endswith('internal') else ['as_trained']):
            di=ci if mode=='mismatch_weights' or arm.endswith('mismatch') else ix
            for ids in np.array_split(ix,10):
                z=m(*get(d,ids,di[ids]));base=d['s'][ids] if arm.startswith('x_') else d['q'][ids]
                vals,curve=metrics(z,d['y'][ids],base)
                arr=torch.stack(list(vals.values()),1).cpu().numpy();cu=curve.cpu().numpy()
                for rr,row,fr in zip([d['rows'][i] for i in ids],arr,cu):
                    meta=dict(**rr,arm=arm,seed=seed,mode=mode)
                    out.append(dict(**meta,**dict(zip(vals,row))))
                    leads.extend(dict(**meta,lead=j+1,mse=w) for j,w in enumerate(fr))
    tag='' if final else '_interim'
    source=load_split('source_selection')
    anchors={'Native':d['b'],'Strong':d['v'],'Simple':source['simple'].cuda(),'Linear':source['linear'].cuda(),'S':d['s'],'BIV':d['q']}
    for nm,field in anchors.items():
        a,c=metrics(field,d['y'],field);v=torch.stack(list(a.values()),1).cpu().numpy()
        for rr,row,fr in zip(d['rows'],v,c.cpu().numpy()):
            meta=dict(**rr,arm=nm,seed=0,mode='as_trained');out.append(dict(**meta,**dict(zip(a,row))))
            leads.extend(dict(**meta,lead=j+1,mse=w) for j,w in enumerate(fr))
    win=pd.DataFrame(out);fr=pd.DataFrame(leads)
    win.to_csv(ROOT/f'decoder_windows{tag}.csv.gz',index=False);fr.to_csv(ROOT/f'decoder_leads{tag}.csv.gz',index=False)
    metrics_cols=['mse','first','early','late','within','lag1','lag4','mean_field','delta_power','shape_credit','mean_credit','fluct_corr','amplitude_credit','pred_fluct','true_fluct']
    fs=win.groupby(['arm','file','mode','seed'])[metrics_cols].mean().reset_index();fs.to_csv(ROOT/f'decoder_file_seed{tag}.csv.gz',index=False)
    raw=fs.groupby(['arm','file','mode'])[metrics_cols].mean().reset_index()
    table=raw.groupby(['arm','mode'])[metrics_cols].mean().reset_index();table.to_csv(ROOT/f'decoder_scores{tag}.csv',index=False)
    def paired(a,b):
        assert a.index.equals(b.index)
        ix=np.random.default_rng(3370).integers(len(a),size=(10000,len(a)))
        av,bv=a.to_numpy(),b.to_numpy()
        lo,hi=np.quantile(100*(1-av[ix].mean(1)/bv[ix].mean(1)),[.025,.975])
        return dict(files=len(a),wins=(a<b).sum(),candidate=a.mean(),baseline=b.mean(),gain=100*(1-a.mean()/b.mean()),lo=lo,hi=hi)
    pairs=[]
    for nm,bs,mis in [('x_internal','x_only','x_mismatch'),('q_internal','q','q_mismatch')]:
        for metric in metrics_cols[:8]:
            g=raw.pivot(index='file',columns=['arm','mode'],values=metric)
            a=(nm,'as_trained')
            for comp in [(bs,'as_trained'),(mis,'as_trained'),(nm,'mismatch_weights'),('S' if nm[0]=='x' else 'BIV','as_trained')]:
                if a in g and comp in g:pairs.append(dict(readout='neural',arm=nm,control='@'.join(comp),metric=metric,**paired(g[a],g[comp])))
    part=pd.read_csv(ROOT/'decoder_partial_windows.csv.gz')
    for kind,t in part.groupby('reference'):
        for metric in ('mse','first','early','late'):
            g=t.groupby(['file','arm'])[metric].mean().unstack()
            for comp in ['paired_physics','mismatch_retrain_additional','mismatch_eval_additional','paired_anchor']:
                pairs.append(dict(readout='fixed_physical_ridge',arm=kind,control=comp,metric=metric,**paired(g.paired_additional,g[comp])))
    pd.DataFrame(pairs).to_csv(ROOT/f'decoder_pairs{tag}.csv',index=False)
    base=load('source_selection');f=source['f'][:2].cuda();c=contrast(f)
    from fine_point import fields
    _,old=fields(base['z'][:2].cuda(),f,True);old=old.reshape(2,20,12,32,64).transpose(1,2)[:,[2,3,6,7]]
    x=source['x'][:2].cuda();b=source['b'][:2].cuda();anchor=SpectralIssue('x_only',42,'orig')
    assert torch.equal(c,old) and all(d['rows'][i]['file']!=d['rows'][j]['file'] and d['rows'][i]['re']==d['rows'][j]['re'] for i,j in zip(ix,ci))
    z0=anchor(x,b,b);z1=anchor(x,-b,b.flip(0));assert torch.equal(z0,z1)
    batch_audit=json.loads((ROOT/'decoder_batch_check.json').read_text())
    assert all(v['5']['head_max']==0 and v['5']['cache_max']<2e-7 for v in batch_audit.values())
    from common import ROOT as PHYSICAL_INPUTS
    physical_manifest=json.loads((PHYSICAL_INPUTS/'inputs.json').read_text())
    native_manifest=json.loads(SOURCEMAN.read_text())
    if final:
        for a in ('x_only','x_internal','x_mismatch'):
            assert sorted(ck['budget'] for n,ck in identity.items() if n.startswith('dec_'+a+'_'))==[1500]*3
        assert len(identity)==12
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        view=fr[fr['mode']=='as_trained'].groupby(['arm','seed','file','lead']).mse.mean().groupby(['arm','file','lead']).mean().groupby(['arm','lead']).mean().unstack(0)
        assert list(view.index)==list(range(1,21))
        view.to_csv(ROOT/'decoder_curves.csv')
        labels={'S':'Spectral history','x_only':'History readout','x_internal':'History + contrasts','x_mismatch':'Mismatch retrain','BIV':'BIV'}
        for metric in ('mse','gain'):
            fig,ax=plt.subplots(figsize=(7.5,3),dpi=160)
            for key,label in labels.items():
                ys=view[key]*1e6 if metric=='mse' else (1-view[key]/view.Native)*100
                ax.plot(view.index,ys,lw=1.5,label=label)
            ax.set(xlabel='Future frame',ylabel='Physical MSE × 10⁶' if metric=='mse' else 'MSE reduction vs Native (%)',xlim=(1,20))
            ax.set_xticks([1,4,8,12,16,20]);ax.legend(frameon=False,loc='upper center',ncol=3,fontsize=7,bbox_to_anchor=(.5,1.20))
            ax.grid(alpha=.2);fig.subplots_adjust(top=.8,left=.13,right=.99,bottom=.19);fig.savefig(ROOT/f'decoder_{metric}.png');plt.close(fig)
    (ROOT/f'decoder_receipt{tag}.json').write_text(json.dumps(dict(models=identity,steps=budget,source_only=True,n_files=15,n_windows=60,fit_files=31,fit_windows=899,
        additional_native_calls=0,stages=[2,3],offsets=[160,224],field_equality_old=float((old-c).abs().max()),S_backbone_replacement_error=float((z0-z1).abs().max()),all_donors_other_file_same_re=True,batch_check=file_hash(ROOT/'decoder_batch_check.json'),cache_storage='branch contrasts encoded fp16 then converted to fp32 for readout',
        paths={p:file_hash(ROOT/p) for p in ('decoder_probe.py','decoder_partial.py','decoder_condition.py','decoder_eval.py','decoder_batch_check.py','DECODER_PROTOCOL.md')},
        data={r:dict(state=native_manifest['splits'][r]['cache'],direct=physical_manifest[r]['cache'],split=native_manifest['splits'][r]['split']) for r in ('fit','source_selection')},native={k:native_manifest[k] for k in ('files','normalization','sampler','sign')},contrast_normalizers='Stored as mean_c and sd_c in each neural head, fitted only on file-weighted source training.',frozen_q=file_hash(STUDY/'mean/biv_42_2250.pt'),frozen_S=file_hash(ROOT.parent/'spec_x_only_orig_42.pt')),indent=2)+'\n')
    print(table[['arm','mode','mse','first','late']].to_string(index=False));print(pd.DataFrame(pairs).query('metric=="mse" and readout=="neural"').to_string(index=False))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--final',action='store_true');run(p.parse_args().final)
