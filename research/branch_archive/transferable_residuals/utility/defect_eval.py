"""Score deployed and privileged predictors on unchanged source only, plus fit-only six-scalar controls."""
import argparse
import json
import pandas as pd
import torch
from issue_basis import ROOT
from utility_fit import device,equal,preload
from utility_eval import metrics
from utility_net import solve,moments
from dynamics import restore_evolution
from defect_net import defect_directions,defect_dictionary,load_defect_net
from defect_fit import add_defect,D


@torch.no_grad()
def fit_constants(data,arm):
    z,w,s,e,rows,*_=data
    de=D(data,arm)
    weights=torch.tensor(equal(rows),device=z.device,dtype=torch.float64)
    gram=z.new_zeros(6,6,dtype=torch.float64)
    dot=z.new_zeros(6,dtype=torch.float64)
    for i in range(0,len(z),6):
        sl=slice(i,i+6)
        a=defect_directions(z[sl],w[sl],de[sl]).flatten(2).double()
        y=(e[sl]-w[sl]).flatten(1).double()
        gram+=torch.einsum('b,bic,bjc->ij',weights[sl],a,a)/y.shape[-1]
        dot+=torch.einsum('b,bic,bc->i',weights[sl],a,y)/y.shape[-1]
    return torch.linalg.solve(gram+1e-6*gram.trace()*torch.eye(6,device=z.device),dot).float()


@torch.inference_mode()
def run(arms,seeds):
    device();ev=restore_evolution()
    tr=add_defect(preload('fit'),ev)
    va=add_defect(preload('source_selection'),ev)
    coeff={a:fit_constants(tr,a) for a in ['def','kin']}
    (ROOT/'utility_defect_constants.json').write_text(json.dumps({k:v.tolist() for k,v in coeff.items()},indent=2))
    nets={(a,seed):load_defect_net(a,seed) for a in arms for seed in seeds}
    raw=[];frames=[];align=[]
    for role,data in [('fit',tr),('source_selection',va)]:
        z,w,s,e,rows,*_=data
        for j in range(0,len(z),6):
            sl=slice(j,j+6);zz,ww,ss,ee=(v[sl] for v in (z,w,s,e))
            preds={}
            for typ in ['kin','def']:
                delta=D(data,typ)[sl]
                b=defect_directions(zz,ww,delta)
                preds[(typ+'global',0)]=ww+(b*coeff[typ][None,:,None,None,None,None]).sum(1)
                u,inv=defect_dictionary(zz,ww,delta)
                truth=moments(ee,ww,u)
                preds[(typ+'oracle',0)]=ww+solve(u,inv,truth)
                for (a,seed),model in nets.items():
                    if not a.startswith(typ):continue
                    d,m=model(zz,ww,ss,delta);preds[(a,seed)]=d
                    if m is not None:
                        stats=torch.stack((m.square(),truth.square(),m*truth,(truth-m).square()),-1).mean((1,2,3)).cpu().numpy()
                        for meta,arr in zip(rows[sl],stats):
                            for k,(p,t,xy,err) in enumerate(arr):
                                align.append(dict(**meta,role=role,arm=a,seed=seed,direction=k,predicted2=p,truth2=t,inner=xy,mse=err))
            for (arm,seed),d in preds.items():
                vals=metrics(ee,d,ww)
                arr=torch.stack(list(vals.values()),1).cpu().numpy()
                ms=(ee-d).square().mean((1,3,4)).cpu().numpy()
                for meta,v,fr in zip(rows[sl],arr,ms):
                    raw.append(dict(**meta,role=role,arm=arm,seed=seed,**dict(zip(vals,v))))
                    if role=='source_selection':
                        frames.extend(dict(**meta,role=role,arm=arm,seed=seed,frame=t+1,mse=err) for t,err in enumerate(fr))
    pd.DataFrame(raw).to_csv(ROOT/'utility_defect_windows.csv.gz',index=False)
    pd.DataFrame(align).to_csv(ROOT/'utility_defect_align.csv.gz',index=False)
    pd.DataFrame(frames).to_csv(ROOT/'utility_defect_frames.csv.gz',index=False)
    p=pd.concat([pd.DataFrame(raw),pd.read_csv(ROOT/'utility_windows.csv.gz')],ignore_index=True)
    cols=list(metrics(ee,ee,ww))
    f=p.groupby(['role','arm','seed','re','file'])[cols].mean().reset_index()
    f.to_csv(ROOT/'utility_all_files.csv.gz',index=False)
    c=f.groupby(['role','arm','seed','re'])[cols].mean().reset_index()
    c.to_csv(ROOT/'utility_all_conditions.csv',index=False)
    c.groupby(['role','arm','seed'])[cols].mean().to_csv(ROOT/'utility_all_scores.csv')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--arms',nargs='*',default=['defmix','kinmix','defutility','defdirect']);p.add_argument('--seeds',nargs='+',type=int,default=[42])
    args=p.parse_args();run(args.arms,args.seeds)
