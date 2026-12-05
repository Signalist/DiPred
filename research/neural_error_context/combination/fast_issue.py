"""All comparison forecasts share one construction of the 12 issued members for each X,b,v."""
import json
import sys
from pathlib import Path
research=Path(__file__).resolve().parents[2]
for module_path in (research/'residual_campaign',research/'transferable_residuals',research/'transferable_residuals/reference/history_adapt',research/'neural_error_context'):
    if str(module_path) not in sys.path:sys.path.insert(0,str(module_path))
import numpy as np
import torch
from bank_twelve import AugmentedLibrary,full_or_subset
from combine_data import ROOT,NAMES,meta,expand_weights,support
from combine_fit import soft,xgb,local_weights
from combine_model import mediated,measured_gram
from dense_combine import Dense,context
from weighted_twelve import DenseTwelve
from scalar_counter import Scalar
from history import restore_history

class FastCombination:
    """Use tag='matched' for original-only fits or 'multi' for original + simulation fits.

    x,b,v must be physical CUDA [B,2,20,32,64]. Each dictionary value is a complete physical forecast.
    Construction fails early if required frozen artifacts are missing. choose arms at issue to omit work.
    """
    def __init__(self,tag='multi',seeds=(42,)):
        if tag not in ('matched','multi'):raise ValueError(tag)
        self.tag=tag;self.lib=AugmentedLibrary();self.trees={};self.dense={};self.wide={}
        self.no_support=restore_history('no_backtest',42)
        self.fixed=json.loads(((ROOT if tag=='matched' else ROOT/tag)/'combine_constants.json').read_text())
        self.online=json.loads((ROOT/tag/'online12.json').read_text())['extra_mae_ratio']
        for k in (6,11,12):
            parent=ROOT if tag=='matched' and k<12 else ROOT/tag
            for name in (f'stack{k}',f'fforma{k}'):
                b=xgb.Booster(params={'nthread':2});b.load_model(str(parent/f'combine_{name}.json'));b.set_param({'nthread':2});self.trees[name]=(b,k)
        for t in (('orig','stress') if tag=='matched' else ('multi',)):
            n=Dense().cuda().eval();n.load_state_dict(torch.load(ROOT/f'dense_{t}_42.pt',map_location='cuda')['weights']);self.dense['dense_'+t]=n
        for seed in seeds:
            n=DenseTwelve().cuda().eval();n.load_state_dict(torch.load(ROOT/f'weighted12_{tag}_{seed}.pt',map_location='cuda')['weights']);self.wide['weighted12_'+str(seed)]=n
        self.scalar=Scalar.__new__(Scalar)
        self.scalar.arms=json.loads((ROOT/f'scalar_{tag}.json').read_text())['arms']
        self.arms=tuple(NAMES)+('spectral_history','H_no_support','constant6','constant11','cov6')+tuple(self.trees)+tuple(self.dense)+tuple(self.wide)+tuple('scalar_'+k for k in self.scalar.arms)+tuple(f'{name}{k}' for k in (6,11,12) for name in ('median','synapse'))

    @torch.inference_mode()
    def predict(self,x,b,v,arms=None):
        chosen=set(self.arms if arms is None else arms)
        if not chosen.issubset(self.arms):raise ValueError(sorted(chosen-set(self.arms)))
        arr,f,_=self.lib(x,b,v)
        out={k:arr[:,:,i] for i,k in enumerate((*NAMES,'spectral_history')) if k in chosen}
        if 'H_no_support' in chosen:out['H_no_support']=self.no_support.from_features(f)
        if chosen.intersection(self.trees):
            z=meta(x,arr,f).cpu().numpy()
            for name,(net,k) in self.trees.items():
                if name in chosen:
                    a=full_or_subset(z,k);marg=net.inplace_predict(np.ascontiguousarray(a.reshape(-1,a.shape[-1])),predict_type='margin')
                    w=torch.from_numpy(soft(marg).reshape(*a.shape[:-1],k)).to(x.device)
                    out[name]=(arr[:,:,:k]*expand_weights(w)).sum(2)
        for heads,k in ((self.dense,11),(self.wide,12)):
            if chosen.intersection(heads):
                ctx=context(arr[:,:,:k],f)
                for key,n in heads.items():
                    if key in chosen:out[key]=n(ctx,arr[:,:,:k])
        if any(t.startswith('scalar_') for t in chosen):
            pp,_=self.scalar.from_issued(x,arr[:,:,10],arr[:,:,11]);out.update({k:v for k,v in pp.items() if k in chosen})
        raw=None
        for k in (6,11,12):
            key=f'constant{k}'
            if key in chosen:
                w=x.new_tensor(self.fixed['pool'][str(k)])
                out[key]=(arr[:,:,:k]*w[None,None,:,None,None,None]).sum(2)
            stat,dy=f'median{k}',f'synapse{k}'
            if stat in chosen or dy in chosen:
                if raw is None:raw=support(x)
                ratios=self.online if k==12 else self.fixed['extra_mae_ratio']
                s,d=mediated(arr[:,:,:k],raw,ratios,dy in chosen,stat in chosen)
                if stat in chosen:out[stat]=s
                if dy in chosen:out[dy]=d
        if 'cov6' in chosen:
            if raw is None:raw=support(x)
            w=local_weights(measured_gram(raw),self.fixed['local']['lam']).permute(0,1,5,2,3,4)
            idx=torch.tensor([0]*2+[1]*3+[2]*15,device=x.device)
            w=w.index_select(3,idx).repeat_interleave(16,4).repeat_interleave(16,5)
            out['cov6']=(arr[:,:,:6]*w).sum(2)
        assert len(out)==len(chosen)
        return out

    __call__=predict
