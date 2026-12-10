"""Compare jointly trained mixtures with true X-only experts and one frozen issued reference."""
import argparse
import json
import sys
from pathlib import Path
import pandas as pd
import torch
from campaign_tables import paired
from common import legal
from external_data import CACHE,ROOT
from fit_state import device
from state_data import file_hash
from law import Law
from mean.mean_model import restore
from physical_metrics import rows
from forecast_pool import Blend,evidence
from history import restore_history,risk_logits,features,experts

sys.path.insert(0,str(ROOT/'mean/reference_reliability'))
from trend_net import TrendMix
from risk_net import PrefixRisk


class PoolForecast:
    def __init__(self,seeds=(42,43,44),complete=True):
        self.seeds=seeds;self.prior=Law('separable');self.biv=restore('biv',42,2250)
        self.blends={}
        for seed in seeds:
            for arm in ['joint','diagonal','unmeasured','no_reference']:
                net=Blend(arm).cuda().eval();net.load_state_dict(torch.load(ROOT/f'pool_{arm}_{seed}.pt')['weights'])
                self.blends[f'pool_{arm}_{seed}']=net
        if complete:
            for arm in ['constant','no_q_input']:
                net=Blend(arm).cuda().eval();net.load_state_dict(torch.load(ROOT/f'pool_{arm}_42.pt')['weights']);self.blends['pool_'+arm]=net
        self.trends={}
        for seed in seeds:
            for arm in ['trend_free','free']:
                model=(TrendMix(arm) if arm.startswith('trend') else PrefixRisk(arm)).cuda().eval()
                ck=torch.load(ROOT/f'mean/reference_reliability/{arm}_{seed}.pt');model.load_state_dict(ck['weights'])
                self.trends[f'{arm}_{seed}']=model
        self.history={k:restore_history(k,42,tag='_long') for k in ['backtest','no_backtest','direct']}

    def __call__(self,x,b,v):
        z=legal(x,b,v);q=v+self.biv.location(z,self.prior.scale(z))
        feat,fc=evidence(x,q);out=dict(biv=q,strong=v,native=b)
        for arm,net in self.blends.items():
            w=net(feat).permute(0,1,5,2,3,4).repeat_interleave(8,-2).repeat_interleave(8,-1)
            out[arm]=(w*fc).sum(2)
        for label,m in self.trends.items():out[label]=m(x,q)
        hv=features(x)
        for k,m in self.history.items():out['history_'+k]=m(x) if k=='direct' else m.from_features(hv)
        nn,s,mean,paths,risk=hv
        out['empirical_history']=mean+s[:,:,None]*(risk_logits(risk).softmax(2)*paths).sum(2)
        for j,k in enumerate(['mean','last','linear_trend','level_ar','increment_ar','spectral']):out[k]=fc[:,:,j]
        t=x.new_tensor([-.3,-.1,.1,.3]);slope=(x[:,:,-4:]*t[None,None,:,None,None]).sum(2,keepdim=True)
        j=torch.arange(1,21,device=x.device)[None,None,:,None,None]
        out['relax4']=x[:,:,-1:]+slope*(4*(1-(-j/4).exp()))
        return out


def prepare_tables(phase,tag,df):
    roots=['pool_joint','pool_diagonal','pool_unmeasured','pool_no_reference','free','trend_free']
    dat=pd.concat([df]+[df[df.arm.isin([v+f'_{s}' for s in (42,43,44)])].assign(arm=v) for v in roots])
    estimates=[]
    for dom,block in dat.groupby('split'):
        for metric in ['mse','dynamic','mean_field','lag1','lag4']:
            a=block.groupby(['file','arm'])[metric].mean().unstack()
            for name in ['pool_joint','pool_diagonal','pool_unmeasured','pool_no_reference','trend_free','history_backtest']:
                for base in ['native','strong','biv','linear','simple','pool_diagonal','pool_unmeasured','pool_no_reference','pool_constant','pool_no_q_input','mean','last','relax4','empirical_history','history_backtest','history_no_backtest','history_direct','trend_free','free']:
                    if base in a and name!=base:estimates.append(dict(split=dom,arm=name,baseline=base,metric=metric,**paired(a[name],a[base])))
    pd.DataFrame(estimates).to_csv(ROOT/f'{phase}_{tag}_pairs.csv',index=False)


@torch.inference_mode()
def run(phase,seeds,tag,complete):
    device();net=PoolForecast(seeds,complete);out=[]
    for rec in json.loads((ROOT/f'{phase}_cache.json').read_text())['records']:
        f=CACHE/phase/rec['cache'];assert file_hash(f)==rec['sha256'];d=torch.load(f,map_location='cuda')
        preds=net(d['x'],d['b'],d['v']);preds.update(simple=d['simple'],linear=d['linear'])
        meta=[dict(split=rec['domain'],file=rec['file'],group=rec['group'],origin=k) for k in rec['origins']]
        for arm,p in preds.items():out+=rows(meta,arm,p,d['y'],d['v'])
    df=pd.DataFrame(out);df.to_csv(ROOT/f'{phase}_{tag}_leads.csv.gz',index=False)
    df.groupby(['split','file','arm'])[['mse','dynamic','mean_field','lag1','lag4','fluct_corr']].mean().groupby(['split','arm']).mean().to_csv(ROOT/f'{phase}_{tag}_scores.csv')
    prepare_tables(phase,tag,df)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('phases',nargs='+');p.add_argument('--seeds',type=int,nargs='+',default=[42,43,44]);p.add_argument('--quick',action='store_true');p.add_argument('--tag',default='pool');a=p.parse_args()
    for ph in a.phases:run(ph,a.seeds,a.tag,not a.quick)
