"""Observed-history reliability of a frozen defect correction. Source-only regularization selection."""
import argparse
import json
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from scipy.stats import spearmanr
from biv_defect import ROOT,restore_biv,restore_evolution,direction,bpath
from biv_anchored import physical
from dynamics import raw,context
from utility_rebuttal import channels
from utility_fit import preload,equal,device
from issue_basis import UNIT


def avg(x):return x.flatten(1).mean(1)


def estimates(op,linear,hist):
    learned=torch.cat([op(v) for v in hist.split(32)])
    kin=hist[:,:,-1]-hist[:,:,-2]
    lin=torch.cat([UNIT*F.conv2d(channels(h),linear['kernel'],linear['bias'],padding=3) for h in hist.split(32)])+kin
    return learned,lin,kin


@torch.no_grad()
def features(z,s,w,co,op,linear,need_skill=True):
    x,v=raw(z);p=v+w
    if need_skill:
        past_hist=context(x[:,:,:-1])
        ypast=(x[:,:,4:]-x[:,:,3:-1]).transpose(1,2).flatten(0,1)
        obs=estimates(op,linear,past_hist)
        def aobs(pred):return (pred-ypast).square().flatten(1).mean(1).reshape(len(z),16).mean(1)
        past=[aobs(pred) for pred in obs]
    seq=torch.cat((x[:,:,-4:],p),2)
    fut=estimates(op,linear,context(seq[:,:,:-1]))
    delta=(seq[:,:,4:]-seq[:,:,3:-1]).transpose(1,2).flatten(0,1)
    field=lambda t:t.unflatten(0,(len(z),20)).transpose(1,2)
    de=field(fut[0]-delta)
    update=physical(w,de,co)-w
    eps=1e-12
    ratio=lambda a,b:.5*((a+eps)/(b+eps)).log()
    pd=avg(update.square());pw=avg(w.square());ps=avg(s.square())
    size=ratio(pd,ps);cos=avg(update*w)/(pd*pw+1e-30).sqrt()
    shared=[size,ratio(pw,ps),cos,avg((update-update.mean(2,keepdim=True)).square())/(pd+eps)]
    sign=[ratio(past[1],past[0]),ratio(past[2],past[0])] if need_skill else [size*0,size*0]
    dvar=avg(field(delta).square())
    proxy=[ratio(avg(field(fut[0]-q).square()),dvar) for q in fut[1:]]
    def pack(pair):
        return torch.stack([*shared,*pair,size*pair[0],size*pair[1]],1)
    return update,pack(sign),pack(proxy)


def ridge(x,align,energy,w,lam):
    mu=w@x
    sd=np.sqrt(np.maximum(w@(x-mu)**2,1e-8))
    q=np.column_stack((np.ones(len(x)),(x-mu)/sd))
    reg=np.eye(q.shape[1]);reg[0,0]=.01
    gram=q.T@((w*energy)[:,None]*q)+lam*(w@energy)*reg
    rhs=q.T@(w*(align-energy))
    coef=np.linalg.solve(gram,rhs)
    return dict(mean=mu.tolist(),std=sd.tolist(),coef=coef.tolist())


def readout(model,x):
    beta=np.asarray(model['coef'])
    return 1+beta[0]+((x-model['mean'])/model['std'])@beta[1:]


def weights(d):
    return equal(d[['file','re']].to_dict('records'))


def fit_model(tab,kind):
    fields=[f'{kind}_{i}' for i in range(8)]
    x=tab[fields].values;a=tab["align"].values;p=tab.energy.values;base=tab.base_mse.values
    re=tab.re.values
    grid={}
    for l in [.03,.3,3.,30.]:
        scores=[]
        for r in np.unique(re):
            tr,va=re!=r,re==r
            m=ridge(x[tr],a[tr],p[tr],weights(tab[tr]),l)
            g=np.clip(readout(m,x[va]),0.,1.)
            wt=weights(tab[va]);v=base[va]-2*g*a[va]+g*g*p[va]
            full=base[va]-2*a[va]+p[va]
            scores.append(float((wt@v)/(wt@full)))
        grid[l]=scores
    best=min(grid,key=lambda l:.5*(np.mean(grid[l])+max(grid[l])))
    return dict(weights=ridge(x,a,p,weights(tab),best),selected=best,folds=grid)


@torch.inference_mode()
def collect(data,op,biv,linear,co):
    z,_,scale,e,rows=data
    observations=[]
    for j in range(0,len(z),6):
        sl=slice(j,j+6);zz,ss=z[sl],scale[sl];w=biv.location(zz,ss)
        update,skill,proxy=features(zz,ss,w,co,op,linear);res=e[sl]-w
        dynres=res-res.mean(2,keepdim=True);dynd=update-update.mean(2,keepdim=True)
        values=torch.cat((torch.stack((avg(res.square()),avg(update*res),avg(update.square()),
                        avg(dynres.square()),avg(dynres*dynd),avg(dynd.square())),1),skill,proxy),1).cpu().numpy()
        keys=['base_mse','align','energy','base_dynamic','dynamic_align','dynamic_energy']+[f'skill_{i}' for i in range(8)]+[f'proxy_{i}' for i in range(8)]
        observations.extend(dict(**r,**dict(zip(keys,v))) for r,v in zip(rows[sl],values))
    return pd.DataFrame(observations)


class HindcastGate:
    """Physical residual to add to v. 'full' is exactly the two-coefficient BIV branch."""
    def __init__(self,arm='skill',seed=42):
        self.arm=arm;self.data=json.loads((ROOT/f'utility_hindcast_{seed}.json').read_text())
        self.op=restore_evolution(seed);self.biv=restore_biv('biv',seed,2250)
        self.linear=torch.load(ROOT/'utility_linear_transition.pt')
        self.co=torch.tensor(json.loads((ROOT/f'utility_biv_{seed}_anchored.json').read_text())['evolution'],device='cuda')

    @torch.inference_mode()
    def __call__(self,z,s,w=None):
        w=self.biv.location(z,s) if w is None else w
        if self.arm=='off':return w
        if self.arm in ('full','global'):
            update=physical(w,direction('evolution',z,w,self.op,None),self.co)-w
            return w+(1. if self.arm=='full' else self.data['global'])*update
        upd,h,n=features(z,s,w,self.co,self.op,self.linear,need_skill=self.arm=='skill')
        x=h if self.arm=='skill' else n
        ck=self.data[self.arm]['weights'];beta=x.new_tensor(ck['coef'])
        g=(1+beta[0]+((x-x.new_tensor(ck['mean']))/x.new_tensor(ck['std']))@beta[1:]).clamp(0,1)[:,None,None,None,None]
        return w+g*upd


def score(tab,model,role,seed):
    out=[]
    for arm in ['full','off','global','proxy','skill']:
        if arm in ['full','off','global']:unbounded=np.full(len(tab),{'full':1.,'off':0.,'global':model['global']}[arm])
        else:unbounded=readout(model[arm]['weights'],tab[[f'{arm}_{i}' for i in range(8)]].values)
        g=np.clip(unbounded,0,1);full=2*tab['align'].values-tab.energy.values
        actual=2*g*tab['align'].values-g*g*tab.energy.values
        q=tab[['re','file','origin']].copy();q['seed']=seed;q['role']=role;q['arm']=arm;q['gate']=g
        q['full_true_utility']=full;q['full_predicted_utility']=(2*unbounded-1)*tab.energy.values
        q['issued_utility']=actual;q['mse']=tab.base_mse.values-actual
        q['dynamic']=tab.base_dynamic.values-2*g*tab.dynamic_align.values+g*g*tab.dynamic_energy.values
        q['positive_gain']=np.maximum(actual,0.);q['negative_cost']=np.maximum(-actual,0.)
        q['wrong_sign']=((full>0)!=(q.full_predicted_utility>0)).to_numpy().astype(float)
        out.append(q)
    return pd.concat(out)


def summarize():
    d=pd.concat(pd.read_csv(p) for p in sorted(ROOT.glob('utility_hindcast_*_windows.csv.gz')))
    cols=['mse','dynamic','gate','positive_gain','negative_cost','wrong_sign']
    f=d.groupby(['role','arm','seed','re','file'])[cols].mean().reset_index()
    f.to_csv(ROOT/'utility_hindcast_files.csv',index=False)
    f.groupby(['role','arm','seed','re'])[cols].mean().groupby(['role','arm','seed']).mean().to_csv(ROOT/'utility_hindcast_scores.csv')
    r=[]
    for (role,arm,seed),p in d.groupby(['role','arm','seed']):
        a=p.full_true_utility.to_numpy();y=p.full_predicted_utility.to_numpy()
        r.append(dict(role=role,arm=arm,seed=seed,spearman=spearmanr(a,y)[0] if np.std(y)>0 else np.nan,
                   predicted_positive=(y>0).mean(),true_positive=(a>0).mean()))
    pd.DataFrame(r).to_csv(ROOT/'utility_hindcast_sign_ranking.csv',index=False)
    src=f[f.role=='source_selection'].groupby(['arm','re','file'])[cols].mean().reset_index()
    comparisons=[]
    for c in ['mse','dynamic','positive_gain','negative_cost','wrong_sign']:
        v=src.pivot(index=['re','file'],columns='arm',values=c)
        cond=v.index.get_level_values(0)
        rng=np.random.default_rng(58512)
        ids=np.stack([rng.choice(np.flatnonzero(cond==k),(8000,sum(cond==k)),replace=True) for k in sorted(set(cond))],1)
        for a in ['skill','proxy']:
            for b in ['full','global','off','proxy']:
                if a==b or v[b].mean()<=1e-15:continue
                x,y=v[a].values,v[b].values
                bs=100*(1-x[ids].mean((1,2))/y[ids].mean((1,2)).clip(1e-25))
                comparisons.append(dict(metric=c,arm=a,ref=b,score=x.mean(),baseline=y.mean(),gain=100*(1-x.mean()/y.mean()),
                                  lo=np.quantile(bs,.025),hi=np.quantile(bs,.975),files=len(v)))
    pd.DataFrame(comparisons).to_csv(ROOT/'utility_hindcast_pairs.csv',index=False)



def main(seeds):
    device()
    tr=preload('fit')
    linear=torch.load(ROOT/'utility_linear_transition.pt')
    for seed in seeds:
        op=restore_evolution(seed);biv=restore_biv('biv',seed,2250)
        co=torch.tensor(json.loads((ROOT/f'utility_biv_{seed}_anchored.json').read_text())['evolution'],device='cuda')
        training=collect(tr,op,biv,linear,co)
        wt=weights(training);g=np.clip((wt@training['align'])/(wt@training.energy),0.,1.)
        model={kind:fit_model(training,kind) for kind in ['skill','proxy']}
        model['global']=float(g)
        (ROOT/f'utility_hindcast_{seed}.json').write_text(json.dumps(model,indent=2))
        print('frozen',seed,flush=True)
        val=collect(preload('source_selection'),op,biv,linear,co)
        pd.concat([training.assign(role='fit'),val.assign(role='source_selection')]).to_csv(ROOT/f'utility_hindcast_{seed}_features.csv.gz',index=False)
        pd.concat([score(training,model,'fit',seed),score(val,model,'source_selection',seed)]).to_csv(ROOT/f'utility_hindcast_{seed}_windows.csv.gz',index=False)
    summarize()


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('seeds',nargs='*',type=int);a=p.parse_args();main(a.seeds or [42,43,44])
