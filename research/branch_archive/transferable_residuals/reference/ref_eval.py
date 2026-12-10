import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from common import legal
from fit_state import device
from evaluate import metrics
from queries import query
from point import Local,ROOT as JOINT
from ref_model import ROOT,load_reference
from ref_train import dataset,FAMILIES

@torch.inference_mode()
def main(a):
    device()
    out=[];time_rows=[];sens=[]
    models={arm:load_reference(arm,a.seed,tag=a.tag) for arm in a.arms}
    if 'boundary_raw' in models and 'boundary_law' in models:
        boundary,raw=models['boundary_law'],models['boundary_raw']
        models['raw_wrapped']=lambda x,q: raw(x,boundary.coordinate(x,q))
        models['bare_boundary']=lambda x,q: boundary.coordinate(x,q)
    if 'boundary_raw' in models and 'boundary_affine' in models:
        aff,r=models['boundary_affine'],models['boundary_raw']
        models['raw_affine_wrap']=lambda x,q:r(x,aff.coordinate(x,q))
        models['bare_affine']=lambda x,q:aff.coordinate(x,q)
    diff=Local('difference').cuda().eval()
    diff.load_state_dict(torch.load(JOINT/'difference.pt',map_location='cuda')['weights'])
    for role in a.roles:
        data=dataset(role)
        rows=data['rows']
        for i in range(0,len(rows),8):
            sl=slice(i,i+8);x,y=data['x'][sl],data['y'][sl]
            qdict={k:v[sl] for k,v in data['refs'].items()}
            m_hist=x.mean(2,keepdim=True)
            late_scale=torch.linspace(.7,1.3,20,device=x.device)[None,None,:,None,None]
            qdict['time_gain']=m_hist+late_scale*(qdict['native']-m_hist)
            qdict['offset']=qdict['native']+.30*(x[:,:,-4:].mean(2,keepdim=True)-m_hist)
            cx=torch.linspace(0,2*torch.pi,64,device=x.device)[None,None,None,None,:]
            qdict['space_gain']=m_hist+(1+.30*cx.cos())*(qdict['native']-m_hist)
            component=x.new_tensor([.75,1.45])[None,:,None,None,None]
            qdict['component_gain']=m_hist+component*(qdict['native']-m_hist)
            qdict['mean_suppressed']=m_hist.expand_as(x)
            f=qdict['native']-m_hist
            h=(x-m_hist).square().mean((2,3,4),keepdim=True).clamp_min(1e-12).sqrt()
            fixed=f.new_tensor([[1.12,.42],[-.31,.83]])
            qdict['axis_mix']=m_hist+torch.einsum('cd,ndthw->ncthw',fixed.double(),f.double()).float()+h*f.new_tensor([.20,-.12])[None,:,None,None,None]
            theta=torch.linspace(0,.6,20,device=x.device)[None,:,None,None]
            u,v=f.unbind(1)
            qdict['time_rotate']=m_hist+torch.stack((u*theta.cos()-v*theta.sin(),u*theta.sin()+v*theta.cos()),1)
            if a.initial_families:
                qdict={k:q for k,q in qdict.items() if k in ['direct','native','delay','persist','amplitude','simple','linear','offset','time_gain']}
            cache={arm:m.condition(x) for arm,m in models.items() if hasattr(m,'condition')}
            def apply(arm,q):
                m=models[arm]
                return m.from_cache(x,q,cache[arm]) if arm in cache else m(x,q)
            for ref,q in qdict.items():
                yq=query(y-q)
                preds={arm:apply(arm,q) for arm in models}
                preds['unmodified']=q
                if ref=='direct':
                    preds.update(native=qdict['native'],simple=qdict['simple'],linear=qdict['linear'],
                        difference=q+diff(legal(x,qdict['native'],q)))
                for arm,pred in preds.items():
                    allmet,curve=metrics(pred,y,q)
                    add=pred-q;target=y-q
                    met=dict(allmet)
                    met.update(alignment=(target*add).mean((1,2,3,4)),correction_power=add.square().mean((1,2,3,4)),
                               q_utility=target.square().mean((1,2,3,4))-(target-add).square().mean((1,2,3,4)))
                    sq=(query(add)-yq).square().cpu().numpy()
                    val=torch.stack(list(met.values()),dim=1).cpu().numpy()
                    curves=curve.cpu().numpy()
                    for j,row in enumerate(rows[sl]):
                        meta=dict(role=role,reference=ref,arm=arm,seed=a.seed,**row)
                        out.append(dict(**meta,**dict(zip(met,val[j])),
                                        **{f'Q{k+1}_SE':float(v) for k,v in enumerate(sq[j])}))
                        time_rows.extend(dict(**meta,lead=t+1,mse=float(v)) for t,v in enumerate(curves[j]))
            for arm,m in models.items():
                q=qdict['direct'];base=apply(arm,q)
                for k in ('native','persist','amplitude','simple','linear'):
                    other=qdict[k];alt=apply(arm,other)
                    delta=other-q;out_delta=alt-base
                    axes=(1,2,3,4)
                    d2=delta.square().mean(axes)
                    resp=out_delta.square().mean(axes)
                    proj=(out_delta*delta).mean(axes)
                    mid=apply(arm,(other+q)*.5)-(base+alt)*.5
                    # Keep q for the final add-back but replace the reference in the residual decoder.
                    carry=q+(alt-other)
                    stats=torch.stack((d2,resp,proj,mid.square().mean(axes),(base-y).square().mean(axes),(carry-y).square().mean(axes)),1).cpu().numpy()
                    for row,measures in zip(rows[sl],stats):
                        sens.append(dict(role=role,**row,seed=a.seed,arm=arm,other=k,
                            **dict(zip(('input_power','output_power','alignment','midpoint_mse','matched_mse','mismatched_addback_mse'),measures))))
    for name,items in [('windows',out),('leads',time_rows),('response',sens)]:
        pd.DataFrame(items).to_csv(ROOT/f'ref_{name}_{a.seed}{a.suffix}.csv.gz',index=False)
    raw=pd.DataFrame(out)
    first=raw.groupby(['role','file','reference','arm']).mse.mean().reset_index()
    strong=load_wide(a.roles)
    if len(strong):
        first=pd.concat([first,strong],ignore_index=True)
    t=first.groupby(['role','reference','arm']).mse.mean().unstack()
    t.to_csv(ROOT/f'ref_metrics_{a.seed}{a.suffix}.csv')
    pairs=[]
    for (role,ref),g in first.groupby(['role','reference']):
        tab=g.pivot(index='file',columns='arm',values='mse')
        for arm in models:
            for base in ['unmodified','native','simple','linear','difference','wide_K32','aug','direct_y','history_y','residual','response','boundary_raw','boundary_energy','boundary_last','proxy_physical','kinematic','normraw','gauge_amp','boundary_law','boundary_frame','bare_boundary','raw_wrapped','boundary_affine','boundary_cov','boundary_afflast','raw_affine_wrap','bare_affine']:
                if base==arm or base not in tab:continue
                y1,y0=tab[arm].to_numpy(),tab[base].to_numpy()
                ix=np.random.default_rng(3158).integers(len(g.file.unique()),size=(5000,len(y0)))
                lo,hi=np.quantile(100*(1-y1[ix].mean(1)/y0[ix].mean(1)),[.025,.975])
                pairs.append(dict(role=role,reference=ref,arm=arm,baseline=base,seed=a.seed,nfiles=len(y0),
                    wins=int((y1<y0).sum()),gain=100*(1-y1.mean()/y0.mean()),lo=lo,hi=hi))
    pd.DataFrame(pairs).to_csv(ROOT/f'ref_pairs_{a.seed}{a.suffix}.csv',index=False)
    print((t*1.e6).round(3).to_string(),flush=True)

def load_wide(roles):
    w=pd.read_csv(ROOT.parent.parent/'residual_campaign'/'budget_point_windows.csv.gz')
    w=w[w.role.isin(roles)&(w.training==42)&(w.readout=='antithetic')]
    d=w.groupby(['role','file']).mse.mean().reset_index()
    d['reference']='direct';d['arm']='wide_K32'
    return d
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--arms',nargs='+',default=['aug','response','residual','direct_y','history_y'])
    p.add_argument('--roles',nargs='+',default=['source_selection','development','historical'])
    p.add_argument('--seed',type=int,default=42)
    p.add_argument('--suffix',default='')
    p.add_argument('--tag',default='')
    p.add_argument('--initial-families',action='store_true')
    main(p.parse_args())
