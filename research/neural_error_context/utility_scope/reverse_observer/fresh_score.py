"""Precommitted point and distribution scorecard for two previously sealed facilities."""
import argparse
import gzip
from pathlib import Path
import sys
import pandas as pd
import torch

from issued import HERE, Library
SCOPE = HERE.parent
for folder in ('reverse_review','fixed_center','shadow_operator','phase_repair'):
    sys.path.insert(0, str(SCOPE / folder))
from score_panel import Suite
from issue_fixed import FixedSuite
from fixed_history.core import FixedHistory
from score_observer import FieldSuite, models, label
from plain_comparator import PlainComparator
from mix import ReverseMix
from cohorts.ntnu.new_panel import iteration, verified
from physical_metrics import rows as physical
from common import legal
from queries import query
from scoring import empirical_crps
from fit_state import device
from spatial_cycle import residual_image

SPATIAL = [(a,42,1200) for a in ('signed','absolute','none','mismatch','drift','history')]
SPATIAL += [(a,s,1200) for a in ('signed','absolute','none','drift') for s in (7,109)]
SPATIAL += [(a,42,2400) for a in ('signed','none','absolute','drift')]
MIX = [(t,a) for t in ('expanded','wake') for a in ('global','logit','ridge')]
PHASE = ('time','direct','time_history','warp')

class NewSuite:
    def __init__(self, spatial=SPATIAL):
        self.old = Suite()
        self.fixed = FixedSuite()
        self.hist = {s:FixedHistory(s) for s in (42,7,109)}
        self.plain = PlainComparator()
        self.lib = Library()
        self.fields = FieldSuite(models())
        self.spat = {}
        for arm,seed,budget in spatial:
            # Share the large inference stack: only the fitted head varies across repeats.
            from spatial_cycle import SpatialRepair
            ck = torch.load(HERE/f'spatial_{arm}_{seed}_{budget}.pt',map_location='cpu')
            model=SpatialRepair(arm).cuda().eval()
            model.load_state_dict(ck['weights'])
            self.spat[arm,seed,budget]=model
        from spatial_cycle import center_net
        self.centers = {a:center_net(a) for a in ('signed','history')}
        from frozen_heads import FrozenHeads
        self.phase = FrozenHeads()
        self.mix = {k:ReverseMix(*k) for k in MIX}

    @torch.no_grad()
    def forward(self, obs, index):
        x,b,v = (obs[k].cuda() for k in ('x','b','v'))
        out,laws = self.old.forward(obs,index)
        bank = self.old.bank(x,b,v)
        out.update(self.fixed(x,bank))
        for seed,hist in self.hist.items():
            out[f'fixed_history_{seed}'] = hist.from_bank(x,bank)
        out['plain_strong_900'] = self.plain.from_history(x,b,out['fixed_history_42'])
        fields = self.lib(x,b,v)
        for name,forecast in self.fields(x,fields).items():
            if name in out:
                if not torch.allclose(forecast,out[name],rtol=3e-5,atol=2e-6):
                    raise ValueError(f'different definitions for {name}')
            else:out[name]=forecast
        for (track,arm),net in self.mix.items():
            out[f'mix_{track}_{arm}'] = net.from_fields(x,fields)
        images = {arm:residual_image(x,fields,self.fields.obs['expanded'],arm)
                  for arm in ('signed','history','drift')}
        centers = {a:net(x,fields) for a,net in self.centers.items()}
        for (arm,seed,budget),net in self.spat.items():
            name=f'spatial_{arm}_{seed}_{budget}'
            src=arm if arm in ('history','drift') else 'signed'
            base='history' if arm=='history' else 'signed'
            out[name] = net(x,fields,images[src],centers[base])
        phase=self.phase.from_centers(x,fields,centers['signed'],centers['history'])
        assert set(phase)==set(PHASE)
        out.update({f'phase_{arm}_42_900':field for arm,field in phase.items()})
        law=self.old.ev.priors['separable']
        scale=law.scale(legal(x,b,v))
        noise=law.sample(scale,32,torch.Generator(device=x.device).manual_seed(18307+index))
        for name in ('obs_expanded_signed_42_1200','obs_expanded_library_42_1200','obs_expanded_history_42_1200','spatial_signed_42_1200','spatial_none_42_1200','spatial_history_42_1200','mix_expanded_logit','mix_expanded_ridge','plain_strong_900','fixed_history_42','fforma6','phase_time_42_900','phase_direct_42_900'):
            laws[name]=query(noise+(out[name]-v)[None])
        if not all(z.shape==x.shape and z.isfinite().all() for z in out.values()):
            raise ValueError('invalid physical forecast')
        return out,laws

def run(role):
    device()
    identity=verified(role)
    suite=NewSuite()
    point=HERE/f'{role}_point.csv.gz'
    prob=HERE/f'{role}_probability.csv.gz'
    count=0
    with gzip.open(str(point)+'.part','wt') as a,gzip.open(str(prob)+'.part','wt') as b:
        for i,(obs,target,meta) in enumerate(iteration(role)):
            forecasts,laws=suite.forward(obs,i)
            y=target.cuda()
            records=[]
            for name,field in forecasts.items():
                records.extend(physical(meta,name,field,y,forecasts['fforma6']))
            pd.DataFrame(records).to_csv(a,header=i==0,index=False)
            truth=query(y-obs['v'].cuda())
            ev=suite.old.ev
            ev.out=[]
            for name,members in laws.items():
                lo,hi=torch.quantile(members,members.new_tensor([.05,.95]),0)
                ev.scores(meta,name,32,truth,empirical_crps(members,truth),lo,hi)
            pd.DataFrame(ev.out).to_csv(b,header=i==0,index=False)
            count+=len(meta)
            print(role,meta[0]['file'],len(meta),len(forecasts),len(laws),flush=True)
        if not count:
            pd.DataFrame(columns=['file','origin','arm','lead','mse']).to_csv(a,index=False)
            pd.DataFrame(columns=['file','origin','arm','query','crps']).to_csv(b,index=False)
    for dest in (point,prob):Path(str(dest)+'.part').replace(dest)
    print(role,identity,count,flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('role',choices=['ntnu','meshgraphnets'])
    run(p.parse_args().role)
