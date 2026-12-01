"""Numerically check feedback histories and matched first-window interventions on development prefixes."""
import json

import pandas as pd
import torch

from flow import fields, records
from .data import ROOT
from .posterior_rollout import Airfoil, FieldPath, checkpoint, inputs
from wake_audit.evaluate import configure


@torch.inference_mode()
def check():
    primary=json.loads((ROOT/'results/airfoil_development_choice.json').read_text())['primary']
    rows={r['re']:dict(r,start=0) for r in records('development')}
    cases=list(rows.values())
    x=fields(cases,0,20)
    base=FieldPath('dipred')
    sources=inputs()
    weight=torch.load(checkpoint(primary,42),map_location='cuda')['w']
    original=base.system.base
    checks={}
    outputs={}
    for action in ['feedback','minus','energy','drop','prior_after_first']:
        name=primary if action=='feedback' else action+'__'+primary
        histories=[]
        def observe(h):
            histories.append(h.clone())
            return original(h)
        base.system.base=observe
        model=Airfoil(base,sources,name)
        output=model.forecast(x,200,weight)
        outputs[action]=output
        expected=1 if action=='prior_after_first' else 10
        assert len(histories)==expected
        errors=[(histories[0]-x).abs().max()]
        errors += [(h-output[:,:,20*(i-1):20*i]).abs().max() for i,h in enumerate(histories[1:],1)]
        delta=max(float(z) for z in errors)
        assert delta==0
        checks[action]={'native_calls':len(histories),'max_input_minus_previous_release':delta}
    base.system.base=original
    def measure(out):
        v=out[:,:,:20]
        mean=v.mean(2)
        energy=(v-mean.unsqueeze(2)).square().mean((2,3,4))
        return mean,energy
    m0,e0=measure(outputs['feedback'])
    unit=x.square().mean((2,3,4)).sqrt().clamp_min(1.e-8)
    for name in ['minus','energy']:
        m,e=measure(outputs[name])
        gap=float(((m-m0).abs()/unit[:,:,None,None]).max())
        variance=float(((e-e0).abs()/unit.square()).max())
        assert gap<1.e-5 and variance<1.e-5
        checks[name].update(normalized_mean_gap=gap,normalized_fluctuation_energy_gap=variance)
    first_delta=(outputs['feedback'][:,:,:20]-outputs['prior_after_first'][:,:,:20]).abs()
    relative=float((first_delta / unit[:,:,None,None,None]).max())
    checks['prior_after_first']['normalized_initial_field_gap']=relative
    print('Matched first-release maximum relative difference',relative,flush=True)
    assert relative<1.e-5
    real=fields(cases,20,200)
    scores=(outputs['feedback']-real).square().mean((1,3,4)).cpu()
    cached=pd.read_csv(ROOT/'results/matched'/f'dipred_dev_400_original_b42_c42_s42_posterior_{primary}.csv.gz')
    errs=[]
    for i,r in enumerate(cases):
        a=cached[(cached.file==r['file'])&(cached.origin==0)&(cached.t<200)].sort_values('t')
        saved=torch.from_numpy(a[[f'e{j}' for j in range(1,21)]].to_numpy().flatten()).to(scores)
        errs.append(float((saved-scores[i]).abs().max()))
    assert max(errs)<1.e-7
    checks['matched_frame_replay']={'files':[r['file'] for r in cases],'max_absolute_error':max(errs)}
    (ROOT/'results/selected_airfoil_invariants.json').write_text(json.dumps(checks,indent=2)+'\n')
    print(json.dumps(checks,indent=2),flush=True)


if __name__=='__main__':
    configure('cuda')
    check()
