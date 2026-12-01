"""Apply the pre-registered frozen predictors to an independent water-channel experiment."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.nn.functional import adaptive_avg_pool2d

from reliability.backbone import configure
from .data import SEEDS, OUT
from .deploy import Forecast
from .facility_data import CASES, digest
from .seal import verify

REGISTRATION = '00e79fa82da62ece3bfab138f8dc8d18ee41ba0b'
BRANCH = dict(zip(CASES, ('initial', 'upper', 'transition', 'lower', 'asynchronous')))
PERIODS = ((1, 200), (161, 200), (1, 400), (1, 800), (1, 980), (961, 980))
ARMS = ('native', 'reference', 'widesmooth', 'opod_compact_ordered', 'initialmean',
        'last_frame', 'smooth', 'pod_compact_ordered', 'pod_compact_unordered', 'wide_open')


def process(path, case):
    if digest(path) != CASES[case][1]:
        raise ValueError('archive checksum differs from registered file')
    with np.load(path, allow_pickle=False) as archive:
        x, y = [archive[k].ravel() for k in ('x', 'y')]
        ti = archive['time'].ravel().astype(np.float64)
        v = archive['velocities']
        mask = archive['mask']
        scales = archive['norm_values']
    if v.shape != (1000, len(y), len(x), 2) or mask.shape != v.shape[:-1] or scales.shape != (2, 2):
        raise ValueError((v.shape, mask.shape, scales.shape))
    if ti.shape != (1000,) or not np.isfinite(ti).all():
        raise ValueError('incomplete timestamps')
    dt = np.diff(ti)
    nominal_dt = float(np.median(dt))
    frame_numbers = np.rint((ti-ti[0])/nominal_dt) if nominal_dt > 0 else np.full(len(ti), -1)
    if dt.min() <= 0 or not np.array_equal(frame_numbers, np.arange(len(ti))):
        raise ValueError(f'not a contiguous regular series, delta range {dt.min()}..{dt.max()}')
    ix = np.flatnonzero((x >= 50) & (x <= 400))
    iy = np.flatnonzero((y >= -100) & (y <= 100))
    ix = ix[np.argsort(x[ix])]
    iy = iy[np.argsort(y[iy])]
    if len(ix) < 64 or len(iy) < 32:
        raise ValueError('documented field of view is unavailable')
    pooled = []
    for start in range(0, len(ti), 20):
        block = np.take(np.take(v[start:start+20], iy, axis=1), ix, axis=2)
        valid = np.take(np.take(mask[start:start+20], iy, axis=1), ix, axis=2)
        physical = (block * (scales[1]-scales[0]) + scales[0]).astype(np.float32)
        valid = np.isfinite(physical) & (np.isfinite(valid) & (valid != 0))[..., None]
        num = torch.from_numpy(np.where(valid, physical, 0)).permute(0,3,1,2)
        den = torch.from_numpy(valid.astype(np.float32)).permute(0,3,1,2)
        value = adaptive_avg_pool2d(num, (32,64)) / adaptive_avg_pool2d(den, (32,64))
        pooled.append(value)
    data = torch.cat(pooled, 0).permute(1,0,2,3).unsqueeze(0)
    prefix = data[:, :, :20].clone()
    means = prefix.nanmean(dim=(-2,-1), keepdim=True)
    prefix = torch.where(torch.isfinite(prefix), prefix, means)
    if not torch.isfinite(prefix).all():
        raise ValueError('missing entire prefix component')
    info = dict(case=case, branch=BRANCH[case], dt_median=float(np.median(dt)), dt_min=float(dt.min()),
                dt_max=float(dt.max()), x_mm=[float(x[ix[0]]), float(x[ix[-1]])],
                y_mm=[float(y[iy[0]]), float(y[iy[-1]])], crop_shape=[len(iy),len(ix)],
                finite_prefix=float(data[:,:,:20].isfinite().float().mean()),
                finite_target=float(data[:,:,20:].isfinite().float().mean()), md5=CASES[case][1])
    return prefix.cuda(), data[:, :, 20:].cuda(), info


def metric_rows(v, y, case, domain, seed, arm):
    if v.shape != y.shape or not torch.isfinite(v).all():
        raise ValueError((case, domain, seed, arm, v.shape))
    valid = y.isfinite()
    err = torch.where(valid, (v.double()-y.double()).square(), 0).sum((0,1,3,4))
    counts = valid.sum((0,1,3,4))
    if not (counts > 0).all():
        raise ValueError('an entire verification frame is missing')
    windows = (err.reshape(-1,20).sum(1) / counts.reshape(-1,20).sum(1)).cpu().tolist()
    raw = [dict(case=case,domain=domain,seed=seed,arm=arm,first=1+20*j,mse=m) for j,m in enumerate(windows)]
    scores = []
    for lo, hi in PERIODS:
        loss = float(err[lo-1:hi].sum()/counts[lo-1:hi].sum())
        scores.append(dict(case=case,branch=BRANCH[case],domain=domain,seed=seed,arm=arm,period=f'{lo}-{hi}',mse=loss))
    return raw, scores


def evaluate(folder):
    configure()
    verify()
    inputs = []
    metadata = []
    for case in CASES:
        x, y, info = process(folder / (case+'.npz'), case)
        inputs.append((case,x,y))
        metadata.append(info)
    raw, scores = [], []
    with torch.inference_mode():
        for domain in ('forced','station'):
            for seed in SEEDS:
                for arm in ARMS:
                    if arm == 'wide_open':
                        model = Forecast(domain,seed,'smoothopen')
                        model.schedule = list(Forecast(domain,seed,'widesmooth').schedule)
                    elif arm != 'last_frame':
                        model = Forecast(domain,seed,arm)
                    for case,x,y in inputs:
                        pred = x[:,:,-1:].expand_as(y) if arm == 'last_frame' else model(x,980)
                        win, sums = metric_rows(pred,y,case,domain,seed,arm)
                        raw.extend(win)
                        scores.extend(sums)
                print('scored',domain,seed,flush=True)
    data = pd.DataFrame(scores)
    pd.DataFrame(raw).to_csv(OUT/'facility_windows.csv.gz',index=False)
    data.to_csv(OUT/'facility_case_scores.csv',index=False)
    result = []
    for (domain,period), group in data.groupby(['domain','period']):
        by_case = group.groupby(['case','arm']).mse.mean().unstack()
        num = by_case['widesmooth']
        for arm in ARMS:
            denom = by_case[arm]
            result.append(dict(domain=domain,period=period,against=arm,mse=num.mean(),base=denom.mean(),
                               improvement=100*(1-num.mean()/denom.mean()),wins=int((num<denom).sum()),
                               cases=len(num)))
    pd.DataFrame(result).to_csv(OUT/'facility_comparisons.csv',index=False)
    (OUT/'facility_identity.json').write_text(json.dumps(dict(registration=REGISTRATION,
        doi='10.57745/HPA87O', version=1, cases=metadata, starts=[0],frames=980,seeds=list(SEEDS),
        facility_count=1),indent=2)+'\n')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('folder',type=Path)
    evaluate(p.parse_args().folder)
