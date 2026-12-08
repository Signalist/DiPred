"""Partition whole-window velocity error and compare issued direction alignment by scale."""

from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F

from acquire import CACHE, save
from acquire_poitiers import sha_file, write
from expanded_velocity_replay import ANCHOR_LABEL, CASE_KEYS, HISTORY, OUT as TRANSFER, read_issued
from fit_horizon_state import save_receipt
from measured_replay import EXPANDED, cache
from run_innovations import read_json
from score_external import GZIP

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'development'
SCALES = (1, 2, 4, 8, 16)
LEAD_BLOCKS = {'first5': slice(0, 5), 'middle10': slice(5, 15), 'last5': slice(15, 20)}


def decomposition(v):
    averages = [v]
    for side in SCALES[1:]:
        mean = F.avg_pool3d(v, kernel_size=(1, side, side))
        averages.append(mean.repeat_interleave(side, -2).repeat_interleave(side, -1))
    pieces = [a-b for a,b in zip(averages, averages[1:])] + [averages[-1]]
    torch.testing.assert_close(sum(pieces), v, rtol=1e-11, atol=1e-13)
    power = sum(q.square().sum((-1,-2)) for q in pieces)
    torch.testing.assert_close(power, v.square().sum((-1,-2)), rtol=1e-11, atol=1e-13)
    return {f'detail_{s}_{2*s}' if s < SCALES[-1] else 'mean_16': q for s,q in zip(SCALES,pieces)}


def issue():
    issued, binding, _ = read_issued()
    past, observed = cache(EXPANDED, 'observed.json')
    assert binding['data']['expanded_observed'] == observed
    meta = pd.DataFrame(issued['rows'])[CASE_KEYS]
    assert meta.equals(pd.DataFrame(past['rows'])[CASE_KEYS])
    points = issued['predictions']
    p = points[ANCHOR_LABEL].double()
    x = past['x'].double()
    native = points['native'].double()-p
    trend = (x[:, :, -1:] - x[:, :, -5:-4]) * p.new_tensor(np.arange(1, 21)).view(1, 1, 20, 1, 1)/4
    views = dict(native=native, history=points[HISTORY].double()-p,
                 observed_trend=trend, reflected_native=native.flip(-1))
    actions = {arm: v - v.mean(dim=2, keepdim=True) for arm,v in views.items()}
    OUT.mkdir(exist_ok=True)
    lineage = dict(code=sha_file(__file__), protocol=sha_file(ROOT/'PROTOCOL.md'), input=observed,
                   previous_issue=sha_file(TRANSFER/'issue.json'), scored_window=binding['data']['expanded_forecast'])
    file = CACHE/f'spatial-scale-{lineage["code"][:16]}-{lineage["previous_issue"][:16]}.pt'
    save(dict(point=p, directions=actions), file)
    meta.to_csv(OUT/'windows.csv', index=False)
    write(OUT/'issued.json', dict(lineage, archive=file.name, tensor=sha_file(file), windows=sha_file(OUT/'windows.csv'),
                                  target_reads=0, native_denoises=0))


def score():
    lock = read_json(OUT/'issued.json')
    assert lock['code'] == sha_file(__file__) and lock['windows'] == sha_file(OUT/'windows.csv')
    path = CACHE/lock['archive']
    assert lock['target_reads'] == 0 and lock['tensor'] == sha_file(path)
    field = torch.load(path, map_location='cpu', weights_only=True)
    receipt = read_json(EXPANDED/'target.json')
    assert receipt['issue'] == lock['scored_window'] and receipt['cross_original_exact_overlap'] == 0
    target, proof = cache(EXPANDED, 'target.json')
    p = field['point']
    reference = target['y'].double()-p
    total = reference.square().mean((1,2,3,4))
    residual = decomposition(reference)
    moves = {k: decomposition(v) for k,v in field['directions'].items()}
    center = decomposition(p)
    meta = pd.read_csv(OUT/'windows.csv')
    parts = []
    for scale, e in residual.items():
        for block, indices in LEAD_BLOCKS.items():
            observed = e[:,:,indices].flatten(1)
            band_error = observed.square().sum(1)/e[0].numel()
            flow_power = center[scale][:,:,indices].diff(dim=2).square().mean((1,2,3,4))
            for arm,v in moves.items():
                shape = v[scale][:,:,indices].flatten(1)
                norm = shape.norm(dim=1)
                cosine = (observed*shape).sum(1)/(observed.norm(dim=1)*norm).clamp_min(1e-16)
                amplitude = .1 * flow_power.sqrt() * np.sqrt(shape.shape[1])
                change = shape*(amplitude/norm.clamp_min(1e-16))[:,None]
                power = change.square().sum(1)/e[0].numel()
                alignment = (observed*change).sum(1)/e[0].numel()
                parts.append(meta.assign(scale=scale, lead_block=block, arm=arm, mse=total.numpy(),
                    band_mse=band_error.numpy(), cosine=cosine.numpy(), correction_energy=power.numpy(),
                    twice_alignment=(2*alignment).numpy(), net_gain=(2*alignment-power).numpy(),
                    positive_oracle=(alignment.clamp_min(0).square()/power.clamp_min(1e-16)).numpy()))
    raw = pd.concat(parts, ignore_index=True)
    raw.to_csv(OUT/'window_scales.csv.gz', index=False, compression=GZIP)
    metrics = ['mse','band_mse','cosine','correction_energy','twice_alignment','net_gain','positive_oracle']
    average = raw.groupby(['file','scale','lead_block','arm'], as_index=False)[metrics].mean()
    average = average.groupby(['scale','lead_block','arm'], as_index=False)[metrics].mean()
    for name in ('band_mse','net_gain','positive_oracle'):
        average[name+'_pct'] = 100*average[name]/average.mse
    for _, rows in average.groupby('arm'):
        assert abs(rows.band_mse_pct.sum()-100) < 1e-9
    average.to_csv(OUT/'scales.csv', index=False)
    save_receipt(OUT,'receipt.json', issue=sha_file(OUT/'issued.json'), target=proof, source_files=meta.file.nunique(),
                 windows=len(meta), native_denoises=0, new_confirmation_opened=0)
    print(average.query('arm == "native"').sort_values('band_mse_pct', ascending=False).head(8)[[
        'scale','lead_block','band_mse_pct','cosine','net_gain_pct','positive_oracle_pct']].round(5).to_string(index=False))


if __name__=='__main__':
    torch.set_num_threads(4)
    with torch.inference_mode():
        issue()
        score()
