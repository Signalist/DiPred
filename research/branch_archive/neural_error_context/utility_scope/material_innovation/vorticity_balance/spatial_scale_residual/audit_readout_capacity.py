"""Separate learned amplitude transfer from the exact output-space capacity."""

import argparse
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch

from acquire_poitiers import sha_file
from audit_free_increments import diagnostics
from data_band import MatchedWindows
from density_model import prepare
from fit_broad_coverage import load_supervision
from fit_dictionary import BASIS, COVERAGE, EXPERTS, batches
from fit_horizon_state import save_receipt, verify
from fit_pairs import AUX, auxiliary
from fit_scale_readout import ARMS, OUT, ROOT, STEPS, mismatch, restore
from hidden_cache import HiddenArchive, tensor_keys
from issue_base_broad import original_issued
from issue_direction_panel import TAG
from prepare_broad_context import OUT as CONTEXT, load_context
from ridge_data import FOLDS
from scale_readout import average, bands, centered, expand, inputs, predict
from score_components import checked
from score_external import GZIP
from train_prefix import configure

DEST = ROOT/'readout_capacity'
DETAILS = ['reference_mse','twice_alignment','action_energy','corrected_mse']
REGION = {'full':lambda x:x, 'first5':lambda x:x[x.lead.le(5)],
          'middle10':lambda x:x[x.lead.between(6,15)], 'last5':lambda x:x[x.lead.ge(16)]}


def view(meta, name):
    return SimpleNamespace(data={'rows':meta},scope=name)


def projected_error(e):
    delta = expand(centered(sum(bands(average(e,4)))),4)
    torch.testing.assert_close((e*delta).sum((1,2,3,4)),delta.square().sum((1,2,3,4)), rtol=1e-9,atol=1e-11)
    return delta


def forecast_terms(parts, meta, split, key, fold, seed, step, e, delta):
    terms = []
    diagnostics(terms,view(meta,split),key,fold,e,delta.double())
    parts.append(terms[0].assign(seed=seed,checkpoint=step))


def summarize(raw):
    columns = ['scope','checkpoint','arm','seed']
    key = [*columns,'fold','file','boundary','rate']
    source = raw[raw.scope.eq('source') & raw.arm.ne('space_truth_oracle')]
    ratio = source.groupby(['seed','fold','arm','checkpoint','file'])[DETAILS].mean().groupby(
        level=['seed','fold','arm','checkpoint']).mean()
    ratio = (ratio.twice_alignment/(2*ratio.action_energy)).clip(0).rename('source_scale').reset_index()
    held = raw[raw.scope.eq('held') & raw.arm.ne('space_truth_oracle')]
    cells = held.groupby(key)[DETAILS].mean().reset_index().merge(ratio, validate='many_to_one')
    scale = (cells.twice_alignment/(2*cells.action_energy)).clip(0)
    for name, a in (('source_scale_mse',cells.source_scale),('window_oracle_mse',scale)):
        cells[name] = cells.reference_mse - a*cells.twice_alignment + a.pow(2)*cells.action_energy
    stats = []
    for region, choose in REGION.items():
        rows = choose(raw)
        one = rows.groupby([*columns,'file'])[DETAILS].mean().groupby(level=columns).mean().reset_index()
        one['cosine'] = .5*one.twice_alignment/np.sqrt(one.reference_mse*one.action_energy)
        one['action_energy_pct'] = 100*one.action_energy/one.reference_mse
        one['effect_pct'] = 100*(1-one.corrected_mse/one.reference_mse)
        stats.append(one.assign(region=region))
    ranges = cells.groupby([*columns,'file'])[['reference_mse','corrected_mse','source_scale_mse','window_oracle_mse',
                                            'source_scale']].mean().groupby(level=columns).mean().reset_index()
    for k in ('corrected_mse','source_scale_mse','window_oracle_mse'):
        ranges[k.replace('mse','gain_pct')] = 100*(1-ranges[k]/ranges.reference_mse)
    return pd.concat(stats,ignore_index=True), cells, ranges, ratio


@torch.inference_mode()
def run(seeds):
    source = original_issued()
    truth = load_supervision()
    assert source['rows'] == truth['rows']
    roster = checked(CONTEXT,'source_roster.csv')
    system = MatchedWindows()
    archived = HiddenArchive()
    files = {seed:verify(OUT/str(seed)) for seed in seeds}
    dependency = tuple(map(verify,(COVERAGE,BASIS,EXPERTS)))
    aux = verify(AUX)
    actions = []
    for fold, hold in enumerate(FOLDS):
        pack, ids = load_context(fold,'cuda')
        src = roster[roster.fold.eq(fold)].reset_index(drop=True)
        assert ids == src.source_row.to_list() and tensor_keys(pack.anchor) == src.forecast_sha256.to_list()
        x,b = (source[k][ids].cuda() for k in ('x','native'))
        x_train = inputs(x,pack.anchor,b,x.new_tensor(src.rate.to_numpy()),pack.pair,mismatch(src))
        y_train = truth['y'][ids].cuda().double() - pack.anchor.double()
        _,_,_,views = batches(system,archived,fold,*dependency)
        p,item,point = next(q for q in views if q[0].scope == TAG)
        held = p.data['rows'].reset_index(drop=True)
        assert set(held.group).issubset(hold) and set(held.file).isdisjoint(src.file)
        x = p.data['x']
        support = prepare(item,point,x,auxiliary(fold,aux)).pair
        held_data = inputs(x,point,p.data['refs']['native'],x.new_tensor(held.rate.to_numpy()),support,mismatch(held))
        y_held = p.data['y'].double()-point.double()
        for split, reg, e, data in (('source',src,y_train,x_train),('held',held,y_held,held_data)):
            forecast_terms(actions,reg,split,'space_truth_oracle',fold,0,0,e,projected_error(e))
            for seed in seeds:
                run = OUT/str(seed)
                for arm in ARMS:
                    version = f'{fold}/{arm}'
                    assert sha_file(run/version/'receipt.json') == files[seed]['fits'][version]
                    for step in STEPS:
                        model = restore(run/version,step)
                        _,delta = predict(model,data,arm)
                        forecast_terms(actions,reg,split,arm,fold,seed,step,e,delta)
        print(f'Fold {fold}: verified source and held alignment and exact output-space projection.',flush=True)
    raw = pd.concat(actions,ignore_index=True)
    np.testing.assert_allclose(raw.reference_mse-raw.twice_alignment+raw.action_energy,raw.corrected_mse,
                               rtol=1e-10,atol=1e-12)
    scores, window, ranges, calibration = summarize(raw)
    DEST.mkdir(exist_ok=True)
    raw.to_csv(DEST/'leads.csv.gz',index=False,compression=GZIP)
    scores.to_csv(DEST/'alignment.csv',index=False)
    window.to_csv(DEST/'scaling_windows.csv.gz',index=False,compression=GZIP)
    ranges.to_csv(DEST/'scaling_summary.csv',index=False)
    calibration.to_csv(DEST/'source_scales.csv',index=False)
    save_receipt(DEST,'receipt.json',code=sha_file(Path(__file__)),protocol=sha_file(ROOT/'CAPACITY_PROTOCOL.md'),
                 fits={str(s):sha_file(OUT/str(s)/'receipt.json') for s in seeds}, seeds=list(seeds),
                 new_native_denoises=0, new_confirmation_opened=0, diagnostics_only=True)
    pick = scores.query('region=="full" and arm in ["native_signed","space_truth_oracle"]')
    print(pick[['scope','arm','seed','checkpoint','effect_pct','cosine','action_energy_pct']]
          .round(6).to_string(index=False),flush=True)
    print(ranges.query('arm=="native_signed"').round(6).to_string(index=False),flush=True)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--seeds',nargs='+',type=int,choices=(42,7,109),default=[42,7,109])
    configure()
    torch.backends.cuda.matmul.allow_tf32=False
    run(cli.parse_args().seeds)
