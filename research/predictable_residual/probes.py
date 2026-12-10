"""Fit compact observable probes and frozen SimpleRes gates before historical scoring."""
import argparse
import json
import time
from pathlib import Path

import pandas as pd
import torch

from research.residual_20to20.data import CFG, digest
from research.residual_20to20.run import load_model
from research.structured_residual.core import correction
from .physics import FEATURES, bands, basis, observable

GATES = ('lead', 'variable', 'region', 'frequency', 'kinematic')
PROBES = ('location', 'observable', 'direct', 'local_ridge', 'structured')
RIDGE = 0.01


def old_models(cache, device):
    return {seed: load_model(cache/'archive'/'trained'/str(seed)/'C0'/'model.pt', device)
            for seed in CFG['seeds']}


def original(case):
    model, mean, scale = case
    return lambda h, b: correction(model, h, h, b, mean, scale)


def regions(shape, device):
    yy = torch.arange(shape[-2], device=device) * 4 // shape[-2]
    xx = torch.arange(shape[-1], device=device) * 4 // shape[-1]
    return yy[:, None]*4 + xx


def frequency_parts(c, spacing):
    mask = bands(c.shape[-2:], spacing, c.device)
    spectrum = torch.fft.fft2(c, norm='ortho')
    return [torch.fft.ifft2(spectrum * (mask == i), norm='ortho').real for i in range(3)]


def ratios(a, q, dims):
    return (a.mean(dims) / q.mean(dims).clamp_min(1e-30)).clamp(0, 1)


def regress(x, y):
    # Diagonal ridge penalty in normalized coordinates, with an unpenalized intercept.
    x, y = x.double(), y.double()
    covariance = x.T @ x
    penalty = covariance.diag().mean() * RIDGE
    diagonal = x.new_full((x.shape[1],), float(penalty))
    diagonal[0] = 0
    return torch.linalg.solve(covariance + diagonal.diag(), x.T @ y).float()


def design(features, mean, std):
    normalized = ((features-mean) / std).clamp(-8, 8)
    return torch.cat((torch.ones_like(features[..., :1]), normalized), dim=-1)


def structured_design(h, b, spacing, x):
    # The signed basis is shared across u and v, conditioned by low-order kinematics.
    kinematics = x[..., [0, 1, 2, 3, 12, 20, 21, 22]]
    fields = basis(h, b, spacing).permute(0, 3, 4, 5, 2, 1)
    return (fields.unsqueeze(-1) * kinematics[..., None, None, :]).flatten(-2)


def gate_apply(name, params, h, b, c, spacing):
    p = c.new_tensor(params)
    if name == 'lead':
        return c * p.view(1, 1, 20, 1, 1)
    if name == 'variable':
        return c * p.view(1, 2, 1, 1, 1)
    if name == 'region':
        return c * p[regions(b.shape, b.device)]
    if name == 'frequency':
        return sum(x*w for x, w in zip(frequency_parts(c, spacing), p))
    weight = (design(observable(h, b, spacing), p[0, 1:], p[1, 1:]) @ p[2]).clamp(0, 1)
    return c * weight.unsqueeze(1)


def correction_metrics(r, c):
    r2, q, two_a, error = [float(x.mean()) for x in (r.square(), c.square(), 2*r*c, (r-c).square())]
    return dict(native_mse=r2, mse=error, Q=q, **{'2A': two_a},
                rho=two_a/max(2*(r2*q)**.5, 1e-30), gain_pct=100*(1-error/r2))


def load_split(cache, role, device):
    data = torch.load(cache/f'{role}.pt', map_location=device)
    return data['history'], data['base'], data['truth']-data['base'], data['cases']


def spatial_sample(x):
    return x[:, :, 1::4, 1::4]


@torch.no_grad()
def screen(cache, output, spacing, device):
    h, b, r, _ = load_split(cache, 'fit', device)
    hs, bs, rs, cases = load_split(cache, 'selection', device)
    old = old_models(cache, device)
    feats = spatial_sample(observable(h, b, spacing))
    flat = feats.flatten(0, -2)
    mean, std = flat.mean(0), flat.std(0).clamp_min(1e-6)
    z = design(feats, mean, std)
    signed = spatial_sample(r.movedim(1, -1))
    energy = signed.square().mean(-1, keepdim=True)
    levels = energy.clamp_min(1e-12).log()
    probe_weights = {
        'location': regress(z[..., :10].flatten(0, -2), levels.reshape(-1, 1)),
        'observable': regress(z.flatten(0, -2), levels.reshape(-1, 1)),
        'direct': regress(z.flatten(0, -2), signed.reshape(-1, 2)),
    }
    # Separate spatial quadrants preserve a low-capacity regional linear model.
    quadrant = ((feats[..., 0] > 0).long() + 2*(feats[..., 1] > 0).long())
    probe_weights['local_ridge'] = torch.stack(
        [regress(z[quadrant == i], signed[quadrant == i]) for i in range(4)])
    structured = spatial_sample(structured_design(h, b, spacing, design(observable(h, b, spacing), mean, std)))
    design_flat = structured.reshape(-1, structured.shape[-1])
    structured_scale = design_flat.square().mean(0).sqrt().clamp_min(1e-8)
    probe_weights['structured'] = regress(design_flat/structured_scale, signed.reshape(-1, 1)).flatten()/structured_scale
    for label, columns in {
        'velocity': [9,10], 'gradient': [11,14,24], 'vorticity': [12,13],
        'multiscale': [15,16,17,18], 'temporal': [19,20,21,22,23],
    }.items():
        kept = list(range(10)) + [i+1 for i in columns]
        weight = regress(z[...,kept].flatten(0,-2), levels.reshape(-1,1))
        expanded = z.new_zeros((z.shape[-1],1))
        expanded[kept] = weight
        probe_weights['loc_'+label] = expanded
    sample_rows = []
    calibration_rows = []
    parameters = {}
    features = observable(hs, bs, spacing)
    selected_design = design(features, mean, std)
    by_file = {row['file'] for row in cases}
    for name, regression in probe_weights.items():
        if name == 'structured':
            prediction = structured_design(hs, bs, spacing, selected_design) @ regression
        elif name == 'local_ridge':
            group = ((features[..., 0] > 0).long() + 2*(features[..., 1] > 0).long())
            prediction = (selected_design.unsqueeze(-2) @ regression[group]).squeeze(-2)
        else:
            prediction = selected_design[..., :regression.shape[0]] @ regression
        for file in sorted(by_file):
            indices = [i for i, row in enumerate(cases) if row['file'] == file]
            real = rs[indices]
            values = prediction[indices]
            if name in ('location', 'observable') or name.startswith('loc_'):
                true_energy = real.square().mean(1).flatten(-2)
                score = values.squeeze(-1).flatten(-2)
                sorted_idx = score.topk(score.shape[-1]//10, dim=-1).indices
                captured = true_energy.gather(-1, sorted_idx).sum(-1) / true_energy.sum(-1).clamp_min(1e-30)
                # Average frame-wise localization, each origin and Lead equally represented.
                sample_rows.append(dict(method=name, file=file, energy_top10=float(captured.mean())))
            else:
                sample_rows.append(dict(method=name, file=file,
                                        **correction_metrics(real, values.movedim(-1, 1))))
    for seed, model in old.items():
        c = original(model)(h,b)
        cs = original(model)(hs,bs)
        a, q = rs*cs, cs.square()
        region = regions(bs.shape, bs.device)
        spatial_frequency = bands(bs.shape[-2:], spacing, bs.device)
        rf, cf = (torch.fft.fft2(x, norm='ortho') for x in (rs, cs))
        ac, qc = (rf*cf.conj()).real, cf.abs().square()
        cx, rx = spatial_sample(c.movedim(1, -1)), spatial_sample(r.movedim(1, -1))
        weighted = z * cx.square().sum(-1, keepdim=True).sqrt().clamp_min(1e-12)
        target = (cx*rx).sum(-1, keepdim=True) / cx.square().sum(-1, keepdim=True).sqrt().clamp_min(1e-12)
        coefficient = regress(weighted.flatten(0, -2), target.reshape(-1,1)).flatten()
        actual_a = (cx*rx).sum(-1)
        actual_q = cx.square().sum(-1)
        local_alpha = (actual_a / actual_q.clamp_min(1e-12)).clamp(0,1)
        label = torch.stack((actual_a*2-actual_q, local_alpha, (actual_a*2>actual_q).float()),-1)
        fitted = regress(z.flatten(0,-2), label.reshape(-1,3))
        observed_a = (cs*rs).sum(1)
        observed_q = cs.square().sum(1)
        target_alpha = (observed_a/observed_q.clamp_min(1e-12)).clamp(0,1)
        actual = torch.stack((observed_a*2-observed_q,target_alpha,(observed_a*2>observed_q).float()),-1)
        pred = selected_design @ fitted
        for file in sorted(by_file):
            idx = [i for i,row in enumerate(cases) if row['file']==file]
            observed, estimate = [v[idx].reshape(-1,3) for v in (actual,pred)]
            baseline = label.reshape(-1,3).mean(0)
            err = (observed-estimate).square().mean(0)
            const = (observed-baseline).square().mean(0)
            co = ((observed-observed.mean(0))*(estimate-estimate.mean(0))).mean(0)
            cor = co/(observed.std(0)*estimate.std(0)).clamp_min(1e-24)
            for j, target_name in enumerate(('net_gain','bounded_alpha','helps')):
                calibration_rows.append(dict(file=file,seed=seed,target=target_name,mse=float(err[j]),
                                             constant_mse=float(const[j]),correlation=float(cor[j])))
        settings = {
            'lead': ratios(a, q, (0, 1, 3, 4)).tolist(),
            'variable': ratios(a, q, (0, 2, 3, 4)).tolist(),
            'region': [float(ratios(a[..., region == j], q[..., region == j], (0, 1, 2, 3)))
                       for j in range(16)],
            'frequency': [float(ratios(ac[..., spatial_frequency == j], qc[..., spatial_frequency == j],
                                      (0, 1, 2, 3))) for j in range(3)],
            'kinematic': torch.stack((torch.cat((mean.new_zeros(1), mean)),
                                      torch.cat((std.new_ones(1), std)), coefficient)).tolist(),
        }
        parameters[str(seed)] = settings
        for name, p in settings.items():
            delta = gate_apply(name, p, hs, bs, cs, spacing)
            for file in sorted(by_file):
                indices = [i for i, row in enumerate(cases) if row['file'] == file]
                sample_rows.append(dict(method=name, file=file, seed=seed,
                                        **correction_metrics(rs[indices], delta[indices])))
        alpha = float(ratios(a, q, (0, 1, 2, 3, 4)))
        for file in sorted(by_file):
            indices = [i for i, row in enumerate(cases) if row['file'] == file]
            sample_rows.append(dict(method='global', file=file, seed=seed,
                                    **correction_metrics(rs[indices], alpha*cs[indices])))
    pd.DataFrame(calibration_rows).to_csv(output/'gate_target_probes.csv',index=False)
    pd.DataFrame(sample_rows).to_csv(output/'probe_selection.csv', index=False)
    (output/'probes.json').write_text(json.dumps({
        'fit_sha256': digest(cache/'fit.pt'), 'selection_sha256': digest(cache/'selection.pt'),
        'probe_code_sha256': digest(Path(__file__)), 'spacing': spacing, 'ridge': RIDGE,
        'feature_names': FEATURES, 'probe_mean': mean.tolist(), 'probe_std': std.tolist(),
        'probe_weights': {key: value.tolist() for key, value in probe_weights.items()},
        'gates': parameters}, indent=2) + '\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('cache', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--device', default='cpu')
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    start = time.monotonic()
    screen(args.cache, args.output, (.003421664, -.003421664, .02), args.device)
    print(f'Probe screening took {time.monotonic()-start:.1f} s', flush=True)


if __name__ == '__main__':
    main()
