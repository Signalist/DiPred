"""Evaluate frozen signed-coordinate and forecast-abstention heads on full physical trajectories."""
import argparse
import json
import numpy as np
import pandas as pd
import torch
from campaign_tables import paired
from common import legal
from external_data import ROOT, CACHE
from fit_state import device
from law import Law
from mean.mean_model import restore
from direction_coordinates import Coefficients, choose_basis, representation, unpatch
from reference_abstention import Decision
from history_bridge import restore_parts
from physical_metrics import rows
from state_data import file_hash
from evaluate_v2 import Evaluator

DIRECTION = ('ortho','normalized','q_only','raw','no_risk','history_only')
DECISION = ('sparse','soft','binary','noprefix')


class CoordinateForecast:
    def __init__(self, arms, seeds):
        self.history = restore_parts('learned_risk',42)
        self.scale = Law('separable')
        self.location = restore('biv',42,2250)
        self.networks = {}
        for arm in arms:
            for seed in seeds:
                head = Coefficients(arm) if arm in DIRECTION else Decision(arm)
                family = 'direction' if arm in DIRECTION else 'abstain'
                ck = torch.load(ROOT/f'{family}_{arm}_{seed}.pt',map_location='cpu')
                head.load_state_dict(ck['weights'])
                self.networks[arm,seed] = head.cuda().eval()

    def predict(self,x,q):
        f,h,r,o,m = representation(self.history,x,q)
        pred = {'history':h,'biv':q,'empirical':h+unpatch(r[...,1,:]),'trend':h+unpatch(r[...,2,:])}
        for (arm,seed),head in self.networks.items():
            if arm in DIRECTION:
                basis = choose_basis(arm,r,o)
                c = head(f,m)
                pred[f'{arm}_{seed}'] = h+unpatch((c[...,None]*basis).sum(-2))
            else:
                weights = head(f[...,:10],f[...,10])
                weights = weights.repeat_interleave(8,-2).repeat_interleave(8,-1)
                pred[f'{arm}_{seed}'] = torch.lerp(h,q,weights)
        return pred


@torch.inference_mode()
def run(phase,distribution):
    device()
    model = CoordinateForecast(DIRECTION+DECISION,(42,43,44))
    ev = Evaluator('signed') if distribution else None
    points, single = [], []
    for j,r in enumerate(json.loads((ROOT/f'{phase}_cache.json').read_text())['records']):
        f = CACHE/phase/r['cache']
        assert file_hash(f)==r['sha256']
        d = torch.load(f,map_location='cuda')
        x,y,v = d['x'],d['y'],d['v']
        z = legal(x,d['b'],v)
        s = model.scale.scale(z)
        q = v+model.location.location(z,s)
        preds = model.predict(x,q)
        preds.update(native=d['b'],simple=d['simple'],linear=d['linear'],strong=v,
                     mean=x.mean(2,keepdim=True).expand_as(x),last=x[:,:,-1:].expand_as(x))
        meta = [dict(split=r['domain'],group=r['group'],file=r['file'],origin=o) for o in r['origins']]
        for name,p in preds.items():
            points.extend(rows(meta,name,p,y,v))
        if ev:
            e = y-v
            noise = model.scale.sample(s,32,torch.Generator(device='cuda').manual_seed(54819+j))
            for name in ['ortho_42','raw_42','sparse_42','history','biv']:
                residual = noise+(preds[name]-v)
                ev.ensemble(meta,name,residual,e,[32])
                for rec,loss in zip(meta,(residual[0]-e).square().flatten(1).mean(1).tolist()):
                    single.append(dict(**rec,arm=name,mse=loss))
    if ev:
        for suffix,table in [('queries',ev.out),('fields',ev.fields),('single',single)]:
            pd.DataFrame(table).to_csv(ROOT/f'{phase}_direction_{suffix}.csv.gz',index=False)
    df = pd.DataFrame(points)
    df.to_csv(ROOT/f'{phase}_direction_leads.csv.gz',index=False)
    methods = DIRECTION+DECISION
    a = pd.concat([df,*[df[df.arm.isin([f'{arm}_{i}' for i in (42,43,44)])].assign(arm=arm) for arm in methods]])
    metrics = ['mse','dynamic','mean_field','lag1','lag4','fluctuation','fluct_corr']
    a.groupby(['split','file','arm'])[metrics].mean().groupby(['split','arm']).mean().to_csv(ROOT/f'{phase}_direction_scores.csv')
    results=[]
    for domain,g in a.groupby('split'):
        for segment,b in [('all',g),('first',g[g.lead==1]),('first5',g[g.lead<=5]),('last5',g[g.lead>15])]:
            for k in (metrics[:5] if segment=='all' else ['mse']):
                z = b.groupby(['file','arm'])[k].mean().unstack()
                for arm in ['ortho','sparse','history_only']:
                    for base in [*methods,'biv','history','empirical','mean','last','native','simple','strong','linear']:
                        if base!=arm:
                            results.append(dict(split=domain,metric=k,segment=segment,arm=arm,baseline=base,**paired(z[arm],z[base])))
    pd.DataFrame(results).to_csv(ROOT/f'{phase}_direction_pairs.csv',index=False)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('phase',nargs='+')
    parser.add_argument('--distribution',action='store_true')
    args=parser.parse_args()
    for ph in args.phase: run(ph,args.distribution)
