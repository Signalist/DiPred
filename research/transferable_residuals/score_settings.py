"""Independently registered history-risk and reference-phase mechanisms on new setting files."""
import json
import sys
import argparse
import numpy as np
import pandas as pd
import torch
from campaign_tables import paired
from common import legal
from external_data import ROOT,CACHE
from fit_state import device
from law import Law
from mean.mean_model import restore
from physical_metrics import rows
from state_data import file_hash
from evaluate_v2 import Evaluator
from score_pool import features,restore_history,risk_logits
from readout_parts import restore_parts
from phase_gate import PhaseGate
from trend_net import TrendMix


class SourceFixed:
    def __init__(self):
        self.scale=Law('separable');self.biv=restore('biv',42,2250);self.net={}
        for seed in (42,7,109):
            for arm in ['learned_risk','explicit_only']:self.net[f'{arm}_{seed}']=restore_parts(arm,seed)
            for arm in ['backtest','no_backtest']:self.net[f'{arm}_{seed}']=restore_history(arm,seed)
        self.phase={}
        for arm in ['phase','phase_blind','hist_clean']:
            for seed in ([42,43,44] if arm=='phase' else [42]):
                m=(TrendMix('hist_clean') if arm=='hist_clean' else PhaseGate(arm)).cuda().eval()
                m.load_state_dict(torch.load(ROOT/f'mean/reference_reliability/{arm}_{seed}.pt')['weights'])
                self.phase[f'{arm}_{seed}']=m

    def __call__(self,x,b,v):
        z=legal(x,b,v);s=self.scale.scale(z);q=v+self.biv.location(z,s);hv=features(x)
        _,hs,hm,hp,hr=hv
        out={'biv':q,'strong':v,'native':b,'mean':hm.expand_as(x),'last':x[:,:,-1:].expand_as(x),
             'empirical':hm+hs[:,:,None]*(risk_logits(hr).softmax(2)*hp).sum(2)}
        for arm,m in self.net.items():out[arm]=m.from_features(hv)
        for arm,m in self.phase.items():out[arm]=m(x,q)
        return out,s


@torch.inference_mode()
def run(phase):
    device();net=SourceFixed();ev=Evaluator('new');out=[]
    for j,rec in enumerate(json.loads((ROOT/f'{phase}_cache.json').read_text())['records']):
        f=CACHE/phase/rec['cache'];assert file_hash(f)==rec['sha256'];d=torch.load(f,map_location='cuda')
        preds,s=net(d['x'],d['b'],d['v']);preds.update(simple=d['simple'],linear=d['linear'])
        meta=[dict(split=rec['domain'],group=rec['group'],file=rec['file'],origin=o) for o in rec['origins']]
        for k,p in preds.items():out+=rows(meta,k,p,d['y'],d['v'])
        noise=net.scale.sample(s,32,torch.Generator(device='cuda').manual_seed(54819+j))
        for k in ['biv','phase_42','phase_blind_42','learned_risk_42','no_backtest_42']:
            ev.ensemble(meta,k,noise+(preds[k]-d['v']),d['y']-d['v'],[32])
    for label,tab in [('queries',ev.out),('fields',ev.fields)]:pd.DataFrame(tab).to_csv(ROOT/f'{phase}_registered_{label}.csv.gz',index=False)
    df=pd.DataFrame(out);df.to_csv(ROOT/f'{phase}_registered_leads.csv.gz',index=False)
    paths={'phase':[42,43,44],'learned_risk':[42,7,109],'explicit_only':[42,7,109],'backtest':[42,7,109],'no_backtest':[42,7,109]}
    all_data=pd.concat([df,*[df[df.arm.isin([f'{k}_{i}' for i in seeds])].assign(arm=k) for k,seeds in paths.items()]])
    all_data.groupby(['split','file','arm'])[['mse','dynamic','mean_field','lag1','lag4','fluct_corr']].mean().groupby(['split','arm']).mean().to_csv(ROOT/f'{phase}_registered_scores.csv')
    table=[]
    for dom,blk in all_data.groupby('split'):
        for metric in ['mse','dynamic','mean_field','lag1','lag4']:
            z=blk.groupby(['file','arm'])[metric].mean().unstack()
            for k in ['phase','learned_risk','backtest']:
                for b in ['strong','biv','simple','native','linear','mean','last','empirical','no_backtest','explicit_only','hist_clean_42','phase_blind_42','learned_risk']:
                    if b!=k:table.append(dict(split=dom,metric=metric,arm=k,baseline=b,**paired(z[k],z[b])))
    pd.DataFrame(table).to_csv(ROOT/f'{phase}_registered_pairs.csv',index=False)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('phase',default='settings',nargs='?');run(p.parse_args().phase)
