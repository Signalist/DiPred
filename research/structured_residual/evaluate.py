import csv
import math
import time

import numpy as np
import torch

from .core import CONFIG, WINDOW, correction, rollout
from .spectrum import describe, similarities


def csv_write(path, rows):
    with path.open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def stack_cases(cases):
    return torch.stack([field for _, field in cases])


@torch.no_grad()
def quick_score(native, model, cases, mean, scale):
    values = []
    n = CONFIG['rollout_batch']
    for start in range(0, len(cases), n):
        field = stack_cases(cases[start:start + n])
        windows = min(10, field.size(2) // WINDOW - 1)
        model.eval()
        for w, (_, _, _, forecast) in enumerate(rollout(native, model, field[:, :, :WINDOW], windows, mean, scale)):
            true = field[:, :, (w + 1)*WINDOW:(w + 2)*WINDOW]
            values.append((forecast - true).square().mean((1, 2, 3, 4)))
    return torch.cat(values).mean().item()


def window_metrics(pred, true, delta, previous_error, std):
    err = pred - true
    mean_err = err.mean(dim=2, keepdim=True)
    pred_fluc = pred - pred.mean(dim=2, keepdim=True)
    true_fluc = true - true.mean(dim=2, keepdim=True)
    pred_e = pred_fluc.square().mean((2, 3, 4))
    true_e = true_fluc.square().mean((2, 3, 4))
    return {
        'mse': err.square().mean((-1, -2)).transpose(1, 2),
        'checkpoint_normalized_mse': (err / std).square().mean((-1, -2)).transpose(1, 2),
        'correction_energy_by_frame': delta.square().mean((-1, -2)).transpose(1, 2),
        'mean_error': mean_err.square().mean((2, 3, 4)),
        'fluctuation_error': (err - mean_err).square().mean((2, 3, 4)),
        'pred_fluctuation_energy': pred_e,
        'true_fluctuation_energy': true_e,
        'fluctuation_correlation': ((pred_fluc * true_fluc).mean((2, 3, 4))
                                    / (pred_e * true_e).sqrt().clamp_min(1e-20)),
        'correction_energy': delta.square().mean((2, 3, 4)),
        'correction_residual_alignment': ((delta * (delta - err)).mean((2, 3, 4)) /
            (delta.square().mean((2, 3, 4)) * (delta - err).square().mean((2, 3, 4))).sqrt().clamp_min(1e-20)),
        'boundary_increment_error': (err[:, :, 0] - previous_error).square().mean((2, 3)),
    }


def pairs(basis, stats, indices, mode):
    i, j = indices
    ok = stats['mode_ok' if mode else 'sub_ok']
    valid = ok[i] & ok[j]
    value = similarities(basis[i], basis[j], mode)
    return value, valid


def spectrum_diagnostics(fields, cases, tag, out, settings):
    """Offline only. All patch bases here describe actual individual frames."""
    rows = []
    base_patch, stride, rank = CONFIG['patch'], CONFIG['stride'], CONFIG['rank']
    rng = np.random.default_rng(44192)
    device = fields.device
    count, horizon = len(fields), fields.size(2)
    windows = horizon // WINDOW
    temporal = np.arange(horizon)
    inside = temporal % WINDOW
    # One origin for each file can be shuffled against the other origin only
    # when both are separated in absolute physical time.
    others = {i: [j for j in range(count) if i != j and cases[j][0]['file'] == cases[i][0]['file']]
              for i in range(count)}
    frame_rows = {}
    for patch, step, k in settings:
        for centered in (False, True):
            data = fields
            if centered:
                data = fields.unflatten(2, (windows, WINDOW))
                data = (data - data.mean(3, keepdim=True)).flatten(2, 3)
            axes, stat = [], []
            for f in data:
                u, info = describe(f.permute(1, 0, 2, 3), patch, step, k)
                axes.append(u)
                stat.append(info)
            axes = torch.stack(axes).flatten(0, 1)
            stat = {key: torch.stack([x[key] for x in stat]).flatten() for key in stat[0]}
            if (patch, step, k) == (base_patch, stride, rank):
                for key, val in stat.items():
                    frame_rows[f'{tag}_{"demeaned" if centered else "raw"}_{key}'] = val.cpu().numpy().reshape(count, horizon)
            for idx, (row, _) in enumerate(cases):
                lag_sets = {}
                lag_list = CONFIG['lag_diagnostics'] if (patch, step, k) == (base_patch, stride, rank) else [1, 10, 40]
                for lag in lag_list:
                    x = temporal[:max(horizon - lag, 0)]
                    if not len(x):
                        continue
                    lag_sets[f'lag_{lag}'] = (idx*horizon + x, idx*horizon + x + lag)
                    if lag < WINDOW:
                        intra = x[(inside[x] + lag) < WINDOW]
                        lag_sets[f'within_window_lag_{lag}'] = (idx*horizon + intra, idx*horizon + intra + lag)
                    if lag == 1:
                        cross = x[inside[x] == WINDOW - 1]
                        lag_sets['boundary_lag_1'] = (idx*horizon + cross, idx*horizon + cross + lag)
                random_distance = rng.integers(WINDOW, horizon - WINDOW + 1, size=horizon) if horizon >= 2 * WINDOW else np.full(horizon, horizon // 2)
                lag_sets['shuffled_same_trajectory_origin'] = (
                    idx*horizon + temporal, idx*horizon + ((temporal + random_distance) % horizon))
                if others[idx]:
                    j = others[idx][0]
                    offset = row['start'] - cases[j][0]['start']
                    y = rng.integers(horizon, size=horizon)
                    invalid = np.abs(temporal + offset - y) < WINDOW
                    while invalid.any():
                        y[invalid] = rng.integers(horizon, size=invalid.sum())
                        invalid = np.abs(temporal + offset - y) < WINDOW
                    lag_sets['shuffled_same_condition_other_origin'] = (idx*horizon + temporal, j*horizon + y)
                peers = [j for j in range(count) if row['group'] == cases[j][0]['group']
                         and row['start'] == cases[j][0]['start'] and row['file'] != cases[j][0]['file']]
                if peers:
                    lag_sets['shuffled_same_Re_other_angle'] = (
                        idx*horizon + temporal, rng.choice(peers, horizon)*horizon + rng.permutation(horizon))
                for label, index in lag_sets.items():
                    i, j = [torch.as_tensor(x, device=device) for x in index]
                    fieldspec = {key: val[idx*horizon:(idx+1)*horizon].float().mean().item() for key, val in stat.items()}
                    results = {}
                    for mode, name in [(False, 'subspace'), (True, 'mode')]:
                        v, valid = pairs(axes, stat, (i, j), mode)
                        nvalid = int(valid.sum())
                        results[name] = v[valid].mean().item() if nvalid else math.nan
                        results[f'{name}_valid'] = nvalid
                    rows.append({
                        'field': tag, 'centered': centered, 'patch': patch, 'stride': step, 'rank': k,
                        'file': row['file'], 'start': row['start'], 're': row['re'], 'aoa': row['aoa'],
                        'pairing': label, 'pairs': len(i), **fieldspec, **results,
                    })
    csv_write(out / f'{tag}_diagnostics.csv', rows)
    return frame_rows


@torch.no_grad()
def evaluate(native, model, cases, mean, scale, out, truth_geometry=False, smoke=False):
    if model is not None:
        model.eval()
    arrays = {}
    errors = []
    truth_residuals = []
    settings = [(CONFIG['patch'], CONFIG['stride'], CONFIG['rank'])]
    if truth_geometry and not smoke:
        settings += [(4, 4, 2), (2, 2, 4)]
    starts = len(cases)
    cohort = [
        {'file': r['file'], 'start': r['start'], 're': r['re'], 'aoa': r['aoa']} for r, _ in cases
    ]
    group_size = CONFIG['rollout_batch']
    for start in range(0, starts, group_size):
        field = stack_cases(cases[start:start + group_size])
        windows = field.size(2) // WINDOW - 1
        initial = field[:, :, :WINDOW]
        series = {}
        previous_error = torch.zeros_like(initial[:, :, -1])
        deltas, residuals = [], []
        for w, (_, base, delta, pred) in enumerate(rollout(native, model, initial, windows, mean, scale)):
            true = field[:, :, (w + 1)*WINDOW:(w + 2)*WINDOW]
            for key, val in window_metrics(pred, true, delta, previous_error, native.std).items():
                series.setdefault(key, []).append(val)
            previous_error = pred[:, :, -1] - true[:, :, -1]
            if model is not None:
                deltas.append(delta)
            if truth_geometry:
                residuals.append(true - base)
        framewise = {'mse', 'checkpoint_normalized_mse', 'correction_energy_by_frame'}
        for key, val in series.items():
            result = torch.cat(val, dim=1) if key in framewise else torch.stack(val, dim=1)
            arrays.setdefault(key, []).append(result.cpu().numpy())
        if deltas:
            errors.append(torch.cat(deltas, dim=2))
        if residuals:
            truth_residuals.append(torch.cat(residuals, dim=2))
    result = {key: np.concatenate(val) for key, val in arrays.items()}
    if errors:
        result.update(spectrum_diagnostics(torch.cat(errors), cases, 'correction', out, settings[:1]))
    if truth_residuals:
        result.update(spectrum_diagnostics(torch.cat(truth_residuals), cases, 'true_residual', out, settings))
    np.savez_compressed(out / 'closed_loop.npz', **result)
    csv_write(out / 'cohort.csv', cohort)
    m = result['mse']
    csv_write(out / 'lead.csv', [
        {'lead': t + 1, 'mse': m[:, t].mean(), 'mse_u': m[:, t, 0].mean(), 'mse_v': m[:, t, 1].mean(),
         'checkpoint_normalized_mse': result['checkpoint_normalized_mse'][:, t].mean()}
        for t in range(m.shape[1])
    ])
    return result


@torch.no_grad()
def timing(native, model, initial, mean, scale):
    if model is not None:
        model.eval()
    device = initial.device
    for _ in range(2):
        list(rollout(native, model, initial, 2, mean, scale))
    torch.cuda.synchronize(device)
    torch.cuda.reset_peak_memory_stats(device)
    baseline = torch.cuda.memory_allocated(device)
    denoiser_calls = 0

    def count_calls(*_):
        nonlocal denoiser_calls
        denoiser_calls += 1

    native_hook = native.predictor.net.register_forward_hook(count_calls)
    before_calls = native.calls
    tick = time.monotonic()
    repetitions = 15
    try:
        for _ in range(repetitions):
            for _window in rollout(native, model, initial, 1, mean, scale):
                pass
        torch.cuda.synchronize(device)
    finally:
        native_hook.remove()
    return {
        'batch': len(initial), 'windows': repetitions,
        'milliseconds_per_window': 1000 * (time.monotonic() - tick) / repetitions,
        'peak_bytes': torch.cuda.max_memory_allocated(device),
        'peak_bytes_above_resident': torch.cuda.max_memory_allocated(device) - baseline,
        'sampler_calls': native.calls - before_calls, 'denoiser_calls': denoiser_calls,
    }


@torch.no_grad()
def shared_cases(native, anchor, cases, mean, scale):
    """Cache the native output on fixed legal C0 histories for immediate comparisons."""
    result = []
    group_size = CONFIG['rollout_batch']
    for start in range(0, len(cases), group_size):
        field = stack_cases(cases[start:start + group_size])
        initial = field[:, :, :WINDOW]
        for w, (history, base, _, _) in enumerate(rollout(native, anchor, initial, field.size(2)//WINDOW - 1, mean, scale)):
            true = field[:, :, (w + 1)*WINDOW:(w + 2)*WINDOW]
            result.append((start, w, initial, history, base, true))
    return result


@torch.no_grad()
def shared_score(model, shared, cases, mean, scale, out):
    if model is not None:
        model.eval()
    horizon = cases[0][1].size(1) - WINDOW
    mse = np.empty((len(cases), horizon, 2), dtype=np.float32)
    for start, w, initial, history, base, true in shared:
        delta = correction(model, initial, history, base, mean, scale)
        errors = (base + delta - true).square().mean((-1, -2)).transpose(1, 2).cpu().numpy()
        mse[start:start + len(initial), w*WINDOW:(w + 1)*WINDOW] = errors
    np.savez_compressed(out / 'common_history.npz', mse=mse)
