"""Frozen point and secondary probabilistic scores on a file-indexed physical panel."""
import argparse
import gzip
import json
import sys
from pathlib import Path
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parent
for folder in ('dynamics', 'cohorts', 'controls'):
    sys.path.insert(0, str(ROOT / folder))
from panel_data import iteration
from scope_issue import restore
from seven_bank import SevenBank
from issue_controls import ControlSuite
from affine_stack import AffineIssue
from issue_matched import MatchedAffineIssue
from utility_scope.dynamics.score import FieldsSuite
from network import issue, representation
from unified_field import Unified
from fit_state import device
from common import legal
from budget_lib import restored as wide_restore
from transport import draw
from evaluate_v2 import Evaluator
from scoring import empirical_crps
from queries import query
from physical_metrics import rows as physical_rows

PRIMARY = 'field_42'
PROTOCOL = (
    'Both numerical shear stages fixed before either velocity read. Primary 1200-step seed42 field vs '
    'equal-budget signed affine, physical MSE over leads 1-20 then equal original files, positive gain '
    '100*(1-candidate/reference). Also require advantage over ordinary affine, history retrain, '
    'H,T and empirical, blend, raw drift and power. Repeat seeds7/109 and 2400 budgets are sensitivities. '
    'Report each Re, start and end regime, all leads, temporal diagnostics. Re is the upper grouping with '
    'only two levels per stage. No adaptation, model selection, scale adjustment or exclusions by score. '
    'Report identical-field sensitivity. Probabilistic common 32-member residual laws are secondary.'
)

class Suite:
    def __init__(self):
        self.bank = SevenBank()
        self.standard = Unified('multi', [])
        self.suite = FieldsSuite(['field', 'power', 'history', 'raw_action', 'blend', 'activity'], [42])
        self.extended = {(a, s, n): restore(a, s, n)
                         for s, n in [(7, 1200), (109, 1200), (42, 2400)]
                         for a in (['field', 'raw_action', 'blend', 'power'] if n == 1200
                                   else ['field', 'raw_action', 'blend'])}
        self.controls = ControlSuite()
        self.affine = {s: AffineIssue(s) for s in (42, 7, 109)}
        self.matched = {n: MatchedAffineIssue(n) for n in (1200, 2400)}
        self.ev = Evaluator('controlled')
        self.wide = wide_restore('correlated',72,'full',4800)

    @torch.inference_mode()
    def forward(self, obs, index):
        x,b,v = (obs[k].cuda() for k in ('x','b','v'))
        bank = self.bank(x,b,v)
        predictions = self.standard(x,b,v,{k:obs[k].cuda() for k in ('linear','simple')},cheap=False)
        predictions.update(self.suite(x,bank))
        predictions.update(self.controls.from_fields(x,bank))
        for s,model in self.affine.items():
            predictions['ordinary_affine_'+str(s)] = model.from_fields(x,bank)
        for n,model in self.matched.items():
            predictions['matched_affine_'+str(n)] = model.from_fields(x,bank)
        for mode in ('full','raw_action'):
            inputs = representation(x,bank,mode)
            for (a,s,n),model in self.extended.items():
                if (a == 'raw_action') == (mode == 'raw_action'):
                    predictions[f'{a}_{s}_{n}'] = issue(model,*inputs)
        z = legal(x,b,v)
        law = self.ev.priors['separable']
        sigma = law.scale(z)
        make_gen = lambda: torch.Generator(device='cuda').manual_seed(18307+index)
        noise = law.sample(sigma,32,make_gen())
        wide = draw(self.wide,z,sigma,noise,4)
        opposite = draw(self.wide,z,sigma,-noise[:16],4)
        predictions['wide_antithetic32'] = v+.5*(wide[:16]+opposite).mean(0)
        independent = self.ev.priors['independent'].sample(sigma,32,make_gen())
        laws = dict(wide_iid=query(wide),separable=query(noise),independent=query(independent))
        for name in (PRIMARY,'matched_affine_1200','T','empirical','native','B','history_42','power_42'):
            laws[name]=query(noise+(predictions[name]-v)[None])
        for name,p in predictions.items():
            if p.shape != b.shape or not p.isfinite().all():raise ValueError(name)
        return predictions,laws

    def score(self,obs,y,meta,index):
        predictions,laws = self.forward(obs,index)
        y = y.cuda()
        frame=[]
        for name,p in predictions.items():frame.extend(physical_rows(meta,name,p,y,predictions['T']))
        truth=query(y-obs['v'].cuda())
        self.ev.out=[]
        for name,qs in laws.items():
            lo,hi=torch.quantile(qs,qs.new_tensor([.05,.95]),dim=0)
            self.ev.scores(meta,name,32,truth,empirical_crps(qs,truth),lo,hi)
        return frame,self.ev.out

def run(phase,it):
    device()
    suite=Suite()
    lead=ROOT/f'{phase}_point.csv.gz'
    law=ROOT/f'{phase}_probability.csv.gz'
    with gzip.open(str(lead)+'.partial','wt') as l,gzip.open(str(law)+'.partial','wt') as q:
        for i,(obs,y,rs) in enumerate(it):
            a,b=suite.score(obs,y,rs,i)
            for dest,rows in ((l,a),(q,b)):
                pd.DataFrame(rows).to_csv(dest,header=i==0,index=False)
            print(phase,rs[0]['file'],len(rs),len(a),len(b),flush=True)
    for name in (lead,law):Path(str(name)+'.partial').replace(name)

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('phase',choices=['confirmation','replication','seoul'])
    args=parser.parse_args()
    if args.phase=='seoul':
        from seoul_panel import iteration as seoul_iter
        run('seoul',seoul_iter())
    else:run('well_'+args.phase,iteration(args.phase))
