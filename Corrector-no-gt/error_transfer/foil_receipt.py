"""Seal an airfoil corrector before applying it to historically used, selection-disjoint records."""
import argparse
import json
import sys
from pathlib import Path

import pandas as pd
import torch

from flow import CHECKPOINT, PROTOCOL, RAW, SOURCE, fields, records
from long_piv import backbone, correction
from .data import ROOT
from .paired_results import summarize
from .posterior_rollout import Airfoil, FieldPath, FourierBase, baseline, checkpoint, inputs, score
from .receipt import digest
from .short_response import asset as wave_asset
from wake_audit.evaluate import configure

HOME = ROOT.parent
SEAL = ROOT/'results/freeze_airfoil_posterior.json'


def key(path):
    path = path.resolve()
    for root, prefix in [(HOME, 'Corrector-no-gt'), (SOURCE.resolve(), '')]:
        try:
            return str(Path(prefix)/path.relative_to(root))
        except ValueError:
            continue
    raise ValueError(path)


def local(name):
    path = Path(name)
    if path.parts[0] == 'Corrector-no-gt':
        return HOME.joinpath(*path.parts[1:])
    return SOURCE/path


def modes(primary):
    name = primary[len('wave_'):] if primary.startswith('wave_') else primary
    regional = name.startswith('region_')
    comparator = primary + '_exchangeable' if 'coherent' in name else primary.replace('ordered','exchangeable')
    simple = 'region_simple' if regional else 'simple'
    core = [primary, comparator, simple, 'open__'+primary, 'static__'+primary, 'reverse__'+primary, 'prior__'+primary]
    if primary.startswith('wave_'):
        core += [a+'__'+primary for a in ('minus','energy','drop','prior_after_first')]
        core += [name]
    if 'coherent' in name:
        regular = name[:-len('_fixed')] if name.endswith('_fixed') else name
        core += [regular, regular+'_amplitude', regular+'_fixed', regular+'_plain']
    core = list(dict.fromkeys(core))
    return core, comparator


def source_hashes():
    result = {role:{r['file']:digest(RAW/r['file']) for r in records(role)}
              for role in ('train','development')}
    dest = ROOT/'results/airfoil_source_hashes.json'
    dest.write_text(json.dumps(result,indent=2,sort_keys=True)+'\n')
    print('Hashed full training and development HDF5 files.',flush=True)


def make(primary):
    if SEAL.exists():
        raise FileExistsError(SEAL)
    choice=json.loads((ROOT/'results/airfoil_development_choice.json').read_text())
    if primary!=choice['primary']:
        raise ValueError('selected primary differs from development decision')
    role_rows = json.loads(PROTOCOL.read_text())['records']
    roles = {r: [{k:v[k] for k in ('file','re','frames')} for v in role_rows[s]]
             for r,s in [('fit','train'),('dev','development'),('test','test')]}
    for a,b in [('fit','dev'),('fit','test'),('dev','test')]:
        for k in ['file','re']:
            assert not ({v[k] for v in roles[a]} & {v[k] for v in roles[b]})
    archived = json.loads((HOME/'long_piv/results/train_naca_sources.json').read_text())
    assert {r['file'] for r in archived['records']} == {r['file'] for r in roles['fit']}
    core, comparator = modes(primary)
    plans = []
    for h, layout in [(400,'original'),(840,'grid')]:
        for operator in ['dipred','foil_fno']:
            arms = core + ['native','flat','background','mean','naca_direction','gain_separate']
            if operator == 'foil_fno':
                arms = arms + ['previous_plus','previous_center']
            plans.append(dict(operator=operator,seed=42,b=42,h=h,layout=layout,arms=arms))
    for s in (7,109):
        plans.append(dict(operator='dipred',seed=s,b=42,h=400,layout='original',arms=[primary,comparator]))
        plans.append(dict(operator='foil_fno',seed=42,b=s,h=400,layout='original',
                          arms=[primary,comparator,'native','flat','previous_plus']))
    paths = {Path(__file__), ROOT/'forecast.py', ROOT/'paired_results.py', ROOT/'foil_archive.py', ROOT/'results/foil_archive_records.json', ROOT/'select_airfoil.py',
             ROOT/'results/airfoil_development_choice.json', ROOT/'results/airfoil_source_hashes.json',
             ROOT/'check_foil.py', ROOT/'results/selected_airfoil_invariants.json',
             HOME/'long_piv/results/freeze.json', HOME/'conditional_rollout/results/roles.json', HOME/'env.sh', CHECKPOINT, PROTOCOL,
             HOME/'residual_evolution/weights/directional_42.pt', HOME/'residual_evolution/weights/distill_42.json',
             HOME/'models/flow_templates.pt', HOME/'models/analogsplit_s20_seed42_r1.pt',
             HOME/'models/analogdiagonal_s20_seed42_r1.pt', ROOT/'weights/local_lags_dipred_ordered.pt',
             ROOT/'weights/gain_bank_dipred.pt', ROOT/'weights/gain_dipred_separate_42_b42.pt', HOME/'long_piv/results/train_naca_sources.json'}
    if 'coherent' in primary:
        paths.add(ROOT/'weights/prefix_global_gain.pt')
    head = HOME/'residual_evolution/weights/A_42.pt'
    paths.add(head if head.exists() else HOME/'spatial_subspace/weights/A_42.pt')
    for s in (42,7,109):
        for m in core if s==42 else (primary,comparator):
            if m.startswith(('reverse__','prior__','minus__','energy__','drop__','prior_after_first__')):
                continue
            path = checkpoint(m,s)
            state = torch.load(path,map_location='cpu')
            assert state['epoch']==2 and state['mode']==m and state['seed']==s,path
            paths.add(path)
        if primary.startswith('wave_'):
            paths.update(wave_asset(m,s) for m in ('ordered','unordered'))
        paths.update((backbone.path('naca',s),correction.filename('naca',s)))
    # Exercise the actual call graph on one training prefix, then capture the imported project code.
    x = fields([dict(records('train')[0],start=0)],0,20)
    for base in (FieldPath('dipred'), FourierBase(42)):
        actual = Airfoil(base,inputs(),primary).forecast(x,40,torch.load(checkpoint(primary,42),map_location='cuda')['w'])
        assert actual.shape == (1,2,40,32,64) and torch.isfinite(actual).all()
    baseline(base,x,40,'previous_plus',correction.load('naca',42))
    for module in tuple(sys.modules.values()):
        path = getattr(module,'__file__',None)
        if not path or not str(path).endswith('.py'):
            continue
        p = Path(path).resolve()
        if HOME in p.parents or (SOURCE.resolve() in p.parents and 'reliability' in p.parts):
            paths.add(p)
    obj = dict(primary=primary,comparator=comparator,roles=roles,plans=plans,
               history='The twelve test trajectories are historical NACA assessment records. Their velocities were not used to choose this round of airfoil methods. Both operators share the same physical records.',
               primary_spans=[[1,200],[161,200]],primary_releases='Original 400-frame releases at 0 and 400. Each begins with twenty observed velocity fields. No observations after release.',
               extension='The 840-frame grid uses every eligible start at stride 420. The longer integrated metrics and last forty frames use those same full-length trajectories.',
               units='Average releases inside files, files inside each physical Re, then weight Re equally. Show individual conditions and paired record wins. Training seeds and backbone swaps are separate contrasts.',
               external='Also evaluate the separately registered unused-record subset of the RealPDEBench foil archive at matched .02 s cadence with 960 forecast frames, both backbones and fixed coefficients. Reynolds numbers have historical use. External effects are kept separate from original NACA results.',
               primary_backbone='Original frozen DiPred. Transfer to NACA-trained FNO uses identical correction weights without calibration on FNO outputs.',
               sha256={key(p):digest(p) for p in sorted(paths)})
    with SEAL.open('x') as out:
        json.dump(obj,out,indent=2)
        out.write('\n')
    print('sealed',len(obj['sha256']),'artifacts',flush=True)


def verify():
    obj = json.loads(SEAL.read_text())
    for name, expected in obj['sha256'].items():
        if digest(local(name)) != expected:
            raise ValueError('artifact differs from foil receipt: '+name)
    return obj


def run():
    obj = verify()
    for plan in obj['plans']:
        op,s,b,h,layout = (plan[k] for k in ('operator','seed','b','h','layout'))
        tag = f'{op}_test_{h}_{layout}_b{b}_c42_s{s}'
        expected = {(r['file'],j,t) for r in obj['roles']['test']
                    for j in ((0,400) if layout=='original' else range(0,r['frames']-h-19,420))
                    if j+20+h<=r['frames'] for t in range(0,h,20)}
        todo = []
        for arm in plan['arms']:
            name = arm if arm in ('native','flat','background','mean','previous_plus','previous_center','naca_direction','gain_separate') else 'posterior_'+arm
            file = ROOT/'results/matched'/f'{tag}_{name}.csv.gz'
            if not file.exists():
                todo.append(arm)
                continue
            index = pd.read_csv(file,usecols=['file','origin','t'])
            if len(index)!=len(expected) or set(index.itertuples(index=False,name=None))!=expected:
                raise ValueError('incomplete earlier run '+str(file))
        if todo:
            score(todo,s,'test',h,layout,op,b)
        for arm in plan['arms']:
            name = arm if arm in ('native','flat','background','mean','previous_plus','previous_center','naca_direction','gain_separate') else 'posterior_'+arm
            q = pd.read_csv(ROOT/'results/matched'/f'{tag}_{name}.csv.gz',usecols=['file','origin','t'])
            assert len(q)==len(expected) and set(q.itertuples(index=False,name=None))==expected
        summarize(op,'test',h,layout,s,b,42,'posterior_'+obj['primary'])
        print('verified planned releases',tag,flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('task',choices=['source-hashes','seal','verify','run'])
    p.add_argument('--primary',choices=['ordered','region_ordered','coherent','region_coherent','wave_coherent_fixed','wave_region_coherent_fixed'])
    a = p.parse_args()
    configure('cuda')
    if a.task=='source-hashes':
        source_hashes()
    elif a.task=='seal':
        if not a.primary:
            p.error('select the primary from development before sealing')
        make(a.primary)
    elif a.task=='verify':
        print('verified',len(verify()['sha256']),'airfoil artifacts')
    else:
        run()
