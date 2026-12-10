"""Score the frozen experiment over all 9,948 historical holdout windows."""
import argparse
import hashlib
import json
import time
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import torch
from torch import nn

from research.residual_20to20.data import digest
from research.structured_residual.core import Native, SOURCE_PROTOCOL, configure
from .corpus import grid
from .oracles import moments, optimum, summarize
from .physics import bands, observable
from .probes import design, gate_apply, old_models, regions
from .protocol import PRIOR, checksums, methods
from .train import ARMS, SEEDS

METRICS = ('mse', 'r2', 'two_A', 'Q', 'truth2')
REGIONS = tuple(f'r{i:02}' for i in range(16)) + ('strong_gradient', 'outer_ring', 'center')
FREQUENCIES = ('low', 'mid', 'high')


def groups(fields, region, high):
    gy, gx = (length//4 for length in region.shape)
    static = fields.reshape(*fields.shape[:-2],4,gy,4,gx).mean((-3,-1)).flatten(-2)
    edge = torch.ones_like(region, dtype=torch.bool)
    edge[4:-4,4:-4] = False
    extras = [
        (fields * high[None, :, None]).sum((-2,-1)) / high.sum((-2,-1))[None, :, None, :],
        fields[..., edge].mean(-1),
        fields[..., ~edge].mean(-1),
    ]
    return torch.cat((static,torch.stack(extras,-1)),dim=-1)


def spectral(rf, cf, freqs):
    a, q = (rf*cf.conj()).real, cf.abs().square()
    r2 = rf.abs().square()
    a_band, q_band, r_band = (
        torch.stack([x[..., freqs == f].sum(-1) for f in range(3)], dim=-1) for x in (a,q,r2))
    score = torch.stack((r_band-2*a_band+q_band, r_band, 2*a_band, q_band), dim=0)
    return score / freqs.numel(), a_band, q_band


def alignment_examples(r, c):
    error = (r-c)
    interior = r[..., 2:-2,2:-2]
    centered = c[..., 2:-2,2:-2]
    unshifted = (interior * centered).mean((1,3,4))
    alternatives = [unshifted]
    for axis in (-1,-2):
        for offset in (-2,-1,1,2):
            alternatives.append((interior * torch.roll(c, offset, dims=axis)[...,2:-2,2:-2]).mean((1,3,4)))
    return torch.stack((
        ((r*c < 0) * c.square()).mean((1,3,4)),
        c.square().mean((1,3,4)),
        torch.stack(alternatives).max(0).values-unshifted,
        error.square().mean((1,3,4)),
    ), dim=-1)


def source(raw, cache, metadata):
    file = metadata['file']
    path = cache/'historical-test'/Path(file).with_suffix('.npz')
    if digest(path) != metadata['baseline_npz_sha256']:
        raise ValueError(f'Frozen backbone cache changed: {file}')
    with h5py.File(raw/file, 'r') as handle:
        spacing = grid(handle)
        fields = np.stack([handle[key][:, ::2, ::2] for key in ('u','v')])
        x, y = [handle[key][::2, ::2] for key in ('x','y')]
    if hashlib.sha256(fields.tobytes()).hexdigest() != metadata['source']['downsampled_sha256']:
        raise ValueError(f'Historical source changed: {file}')
    with np.load(path) as archive:
        starts = archive['starts']
        if not np.array_equal(starts, np.arange(metadata['frames']-39)):
            raise ValueError(f'Incomplete historical origins: {file}')
        return torch.from_numpy(fields).cuda().float(), torch.from_numpy(archive['base']), starts, spacing, x, y


def to_rows(result, file, seed, arm):
    rows = []
    for key, axes in [('field', ('all',)), ('region', REGIONS), ('frequency', FREQUENCIES)]:
        for j, label in enumerate(axes):
            for ch, channel in enumerate('uv'):
                for lead in range(20):
                    raw = result[key][:,ch,lead,j] if key != 'field' else result[key][:,ch,lead]
                    names = METRICS if key != 'frequency' else METRICS[:-1]
                    row = dict(file=file, seed=seed, arm=arm, dimension=key, group=label,
                               channel=channel, lead=lead+1, **dict(zip(names, raw.tolist())))
                    rows.append(row)
    return rows


def timing(model, h, b, native=False):
    def predict():
        return model(h) if native else model(h,b)
    for _ in range(5):
        predict()
    torch.cuda.synchronize()
    start = time.perf_counter()
    for _ in range(35):
        predict()
    torch.cuda.synchronize()
    return (time.perf_counter()-start)/35*1000


def macs(model, h, b, native=False):
    count = []
    hooks = [layer.register_forward_hook(
        lambda op, _, output: count.append(output.numel()*op.in_channels//op.groups*np.prod(op.kernel_size)))
             for layer in model.modules() if isinstance(layer, (nn.Conv2d, nn.Conv3d))]
    model(h) if native else model(h,b)
    for handle in hooks:
        handle.remove()
    return int(sum(count))


@torch.no_grad()
def evaluate(raw, cache, run, output, batch):
    configure()
    frozen = json.loads((run/'freeze.json').read_text())
    if frozen['checksums'] != checksums(cache, run):
        raise ValueError('Frozen files changed')
    output.mkdir(parents=True, exist_ok=True)
    (output/'freeze.json').write_text((run/'freeze.json').read_text())
    model_names = {f'M{i}': frozen[f'M{i}'] for i in (3,4,5)}
    trained = sorted(set(model_names.values()).intersection(ARMS) | {'transport','phase','amplitude'})
    candidates = methods(cache, run, trained, 'cuda')
    old = old_models(cache, 'cuda')
    specs = []
    by_seed = {seed: [] for seed in SEEDS}
    alignment, all_scores, localization = [], [], []
    records = json.loads((PRIOR/'full_test_coverage.json').read_text())
    official = json.loads(SOURCE_PROTOCOL.read_text())['records']['test']
    if [row['file'] for row in records] != [row['file'] for row in official]:
        raise ValueError('Historical coverage differs from the registered evaluation role')
    probe = json.loads((run/'probes.json').read_text())
    for idx, record in enumerate(records):
        fields, bases, starts, spacing, coords_x, coords_y = source(raw, cache, record)
        freq = bands(tuple(fields.shape[-2:]), spacing, fields.device)
        region = regions(fields.shape, fields.device)
        totals, rolling, window_results = {}, {}, {seed: [] for seed in SEEDS}
        representative = {}
        coverage = {}
        for ids, b in zip(torch.from_numpy(starts).split(batch), bases.split(batch)):
            h, x = fields[:, ids.cuda()[:, None]+torch.arange(40, device='cuda')].transpose(0,1).split(20,dim=2)
            b = b.cuda()
            residual = x-b
            rf = torch.fft.fft2(residual, norm='ortho')
            r2, x2 = residual.square(), x.square()
            features = observable(h, b, spacing)
            threshold = features[..., 11].flatten(-2).topk(freq.numel()//10,-1).values[..., -1,None,None]
            high = features[..., 11] >= threshold
            z = design(features, b.new_tensor(probe['probe_mean']), b.new_tensor(probe['probe_std']))
            e2 = r2.mean(1).flatten(-2)
            for name in ('location','observable','loc_gradient','loc_temporal','loc_vorticity','loc_multiscale'):
                model = b.new_tensor(probe['probe_weights'][name])
                score = (z[...,:model.shape[0]]@model).squeeze(-1).flatten(-2)
                points = score.topk(freq.numel()//10,dim=-1).indices
                captured = (e2.gather(-1,points).sum(-1)/e2.sum(-1).clamp_min(1e-30)).sum(0,dtype=torch.float64)
                coverage[name] = coverage.get(name,0.) + captured
            for seed in SEEDS:
                chosen = candidates[seed]
                ordered = {**{f'M{i}': chosen[f'M{i}'] for i in range(3)},
                           **{key: chosen[name] for key,name in model_names.items()}}
                ordered.update({name: chosen[name] for name in frozen['historical_extra_arms']})
                computed = {}
                for arm, model in ordered.items():
                    if arm == 'M0' and seed != SEEDS[0]:
                        continue
                    canonical = model_names.get(arm, arm)
                    if canonical in computed:
                        c, a_band, q_band, measured = computed[canonical]
                    else:
                        if canonical.startswith('gate_'):
                            gate = canonical[5:]
                            c = gate_apply(gate, probe['gates'][str(seed)][gate], h,b,
                                           computed['M1'][0],spacing)
                        else:
                            c = model(h,b)
                        e = (residual-c).square()
                        group_fields = torch.stack((e,r2,2*residual*c,c.square(),x2))
                        spec, a_band, q_band = spectral(rf, torch.fft.fft2(c,norm='ortho'), freq)
                        measured = {'field': group_fields.mean((-2,-1)),
                                    'region': groups(group_fields, region, high),
                                    'frequency': spec}
                        computed[canonical] = c, a_band, q_band, measured
                    key = (seed, arm)
                    if key not in totals:
                        totals[key] = {k: v.sum(1,dtype=torch.float64) for k,v in measured.items()}
                        relative = (measured['field'][0].mean((1,2)) /
                                    measured['field'][4].mean((1,2))).sqrt()
                        totals[key]['relative_l2'] = relative.sum(dtype=torch.float64)
                    else:
                        for k,v in measured.items():
                            totals[key][k] += v.sum(1,dtype=torch.float64)
                        relative = (measured['field'][0].mean((1,2)) /
                                    measured['field'][4].mean((1,2))).sqrt()
                        totals[key]['relative_l2'] += relative.sum(dtype=torch.float64)
                    if arm == 'M1':
                        by_group = moments(residual*c, c.square(), a_band, q_band)
                        window_results[seed].append(optimum(*by_group.pop('window')))
                        attrs = alignment_examples(residual,c).sum(0,dtype=torch.float64)
                        if seed not in rolling:
                            rolling[seed] = {**by_group, 'alignment': attrs}
                        else:
                            for k,v in by_group.items():
                                rolling[seed][k] += v
                            rolling[seed]['alignment'] += attrs
                    if idx == 0 and int(ids[0]) == 0:
                        if arm in ('M0','M1','M2','M3','M4','M5'):
                            real_model = old[seed][0] if arm in ('M1','M2') else model
                            if arm == 'M0':
                                real_model = model = Native()
                            count = (sum(p.numel() for p in real_model.parameters())
                                     if isinstance(real_model, nn.Module) else
                                     (len(probe['feature_names'])+1 if model_names[arm] == 'gate_kinematic'
                                      else len(probe['gates'][str(seed)][model_names[arm][5:]])) +
                                     sum(p.numel() for p in old[seed][0].parameters()))
                            conv = (macs(real_model,h[:1],b[:1],arm=='M0') if isinstance(real_model,nn.Module)
                                    and arm not in ('M1','M2') else
                                    sum(m.out_channels*m.in_channels*np.prod(m.kernel_size)*freq.numel()
                                        for m in old[seed][0].modules() if isinstance(m,nn.Conv2d)))
                            specs.append({'arm':arm, 'seed':seed,'parameters':count + int(arm=='M2'),
                                          'conv_macs':int(conv),
                                          'latency_ms':timing(model,h[:1],b[:1],arm=='M0'),
                                          'scope':'native' if arm=='M0' else 'corrector only',
                                          'gpu':torch.cuda.get_device_name()})
                        if seed == SEEDS[0] and arm in ('M1','M2','M3','M4','M5'):
                            representative[arm] = c[0,:,9].cpu().numpy()
            if idx == 0 and int(ids[0]) == 0:
                z = design(features, b.new_tensor(probe['probe_mean']), b.new_tensor(probe['probe_std']))
                model = b.new_tensor(probe['probe_weights']['observable'])
                np.savez(output/'case.npz', **representative, h=h[0,:,-1].cpu().numpy(),
                         x=x[0,:,9].cpu().numpy(), b=b[0,:,9].cpu().numpy(),
                         features=features[0,9].cpu().numpy(), energy=(z@model)[0,9,...,0].cpu().numpy(),
                         coordinates_x=coords_x, coordinates_y=coords_y, lead=10, case=record['file'])
        rows, relative = [], []
        for (seed,arm), result in totals.items():
            fs, rs = result['field'], result['frequency']
            if not all(torch.isfinite(v).all() for v in result.values()):
                raise ValueError(f'Nonfinite score: {record["file"]}/{seed}/{arm}')
            if not torch.allclose(fs[0], fs[1]-fs[2]+fs[3], rtol=1e-5, atol=1e-10):
                raise ValueError('Attribution identity failed')
            if not torch.allclose(fs[:4], rs.sum(-1), rtol=1e-5, atol=1e-9):
                raise ValueError('Parseval decomposition failed')
            relative.append(dict(file=record['file'], seed=seed, arm=arm, windows=len(starts),
                                 relative_l2=result.pop('relative_l2').item()/len(starts)))
            rows.extend(to_rows({name: value.cpu()/len(starts) for name,value in result.items()},
                                record['file'],seed,arm))
        for seed, values in rolling.items():
            values['window'] = torch.stack(window_results[seed]).sum(0)
            attrs = values.pop('alignment').cpu().numpy()/len(starts)
            for lead, vector in enumerate(attrs, 1):
                alignment.append(dict(file=record['file'], seed=seed, lead=lead,
                                      negative_direction_q=vector[0], total_q=vector[1],
                                      local_shift_alignment_ceiling=vector[2], residual_after_raw_c0=vector[3]))
            by_seed[seed].append({k:v.cpu() for k,v in values.items()})
        for name, values in coverage.items():
            for lead, value in enumerate(values.tolist(),1):
                localization.append(dict(file=record['file'],method=name,lead=lead,
                                         captured_energy_top10=value/len(starts)))
        all_scores.append((rows,relative))
        print(record['file'], len(starts), flush=True)
    oracle = []
    denominator = sum(row['origins'] for row in records)*40*32*64
    for seed, vals in by_seed.items():
        for group, gains in summarize(vals, denominator).items():
            oracle.append(dict(seed=seed, partition=group, bounded_gain=gains[0], unconstrained_gain=gains[1]))
    pd.DataFrame(localization).to_csv(output/'localization.csv',index=False)
    pd.DataFrame(oracle).to_csv(output/'oracle.csv',index=False)
    pd.DataFrame(alignment).to_csv(output/'direction.csv',index=False)
    pd.DataFrame(specs).to_csv(output/'compute.csv',index=False)
    pd.DataFrame(row for series,_ in all_scores for row in series).to_csv(
        output/'attribution.csv.gz',index=False,compression={'method':'gzip','mtime':0})
    pd.DataFrame(row for _,series in all_scores for row in series).to_csv(output/'relative_l2.csv',index=False)
    (output/'coverage.json').write_text(json.dumps(records,indent=2)+'\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ('raw','cache','run','output'):
        parser.add_argument(arg,type=Path)
    parser.add_argument('--batch',type=int,default=24)
    args = parser.parse_args()
    evaluate(args.raw,args.cache,args.run,args.output,args.batch)


if __name__ == '__main__':
    main()
