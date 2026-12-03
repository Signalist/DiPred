"""Fit and validate correctors before freezing the independent assessment."""

import argparse
import json
import time
from pathlib import Path

import torch

from ..structured_residual.core import correction
from .data import CFG, HERE, digest, load_simple, prepare, read_cache, save_json, sync
from .model import JointDenoiser, coefficients, interleaved_mask, noise_state, per_case_mse, sample


def variant_options(variant):
    options = CFG['variants'][variant]
    return options['history_dropout'] > 0, options['guide_band']


def fit(out, device, seed, variant):
    observed, base, truth, _ = read_cache(out, device, 'fit')
    mask_history, _ = variant_options(variant)
    stats = torch.cat((observed, truth), dim=2)
    dims = (0, 2, 3, 4)
    mean = stats.mean(dims, keepdim=True)
    scale = stats.std(dims, keepdim=True).clamp_min(1e-8)
    residual = truth - base
    rms = residual.square().mean(dims, keepdim=True).sqrt().clamp_min(1e-8)
    observed, base, residual = (observed - mean) / scale, (base - mean) / scale, residual / rms

    torch.manual_seed(seed)
    draw = torch.Generator(device=device).manual_seed(seed + 10351)
    mask_draw = torch.Generator(device=device).manual_seed(seed + 53017)
    model = JointDenoiser().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=CFG['learning_rate'],
                                  weight_decay=CFG['weight_decay'])
    batch = CFG['batch']
    trace, totals = [], []
    sync(device)
    started = time.perf_counter()
    for step in range(1, max(CFG['updates']) + 1):
        ids = torch.randint(len(observed), (batch,), generator=draw, device=device)
        h, b, r = observed[ids], base[ids], residual[ids]
        level, endpoint = torch.rand((2, batch), generator=draw, device=device)
        level = torch.where(endpoint < CFG['terminal_time_fraction'], 1., level)
        a, sigma = coefficients(level)
        noise_h = torch.randn(h.shape, generator=draw, device=device)
        noise_r = torch.randn(r.shape, generator=draw, device=device)
        h_s = noise_state(h, noise_h, a, sigma)
        if mask_history:
            phases = torch.randint(4, (batch,), generator=mask_draw, device=device)
            h_s = h_s.masked_fill(interleaved_mask(phases), 0.)
        history, residual_hat = model(h_s, noise_state(r, noise_r, a, sigma), b, level)
        error_h = (history - h).square().mean()
        error_r = (residual_hat - r).square().mean()
        optimizer.zero_grad(set_to_none=True)
        (CFG['history_weight'] * error_h + error_r).backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 5., error_if_nonfinite=True)
        optimizer.step()
        totals.append(torch.stack((error_h.detach(), error_r.detach(), grad_norm.detach())))
        if step % 100 == 0 or step in CFG['updates']:
            means = torch.stack(totals).mean(0).tolist()
            row = dict(zip(('history_loss', 'residual_loss', 'gradient_norm'), means))
            trace.append({'update': step, **row})
            totals.clear()
        if step in CFG['updates']:
            seconds = time.perf_counter() - started
            path = out / f'{variant}-{seed}-{step}.pt'
            torch.save({'state': model.state_dict(), 'mean': mean, 'scale': scale, 'rms': rms,
                        'seed': seed, 'variant': variant, 'update': step}, path)
            print(variant, seed, step, trace[-1], flush=True)
            save_json(path.with_suffix('.json'), {'sha256': digest(path), 'trace': trace,
                                                  'train_seconds': seconds,
                                                  'cumulative_windows': step * batch,
                                                  'fit_data_sha256': digest(out / 'fit.json'),
                                                  'protocol_sha256': digest(HERE / 'protocol.json')})


def load_joint(path, device):
    saved = torch.load(path, map_location=device)
    model = JointDenoiser().to(device).eval().requires_grad_(False)
    model.load_state_dict(saved['state'])
    return model, saved


def paths(observed, role_seed):
    # Generate each draw on CPU so identical windows and sample indices replay across training seeds.
    draw = torch.Generator().manual_seed(role_seed)
    return [(torch.randn(observed.shape, generator=draw).to(observed.device),
             torch.randn(observed.shape, generator=draw).to(observed.device),
             torch.randint(4, (len(observed),), generator=draw).to(observed.device))
            for _ in range(CFG['draws'])]


def predict(model, saved, observed, base, noises, steps, gain, guide_band, chunk=8):
    h = (observed - saved['mean']) / saved['scale']
    b = (base - saved['mean']) / saved['scale']
    masked, _ = variant_options(saved['variant'])
    predictions, histories = [], []
    for noise_h, noise_r, phase in noises:
        samples = []
        for bh, bb, nh, nr, p in zip(h.split(chunk), b.split(chunk), noise_h.split(chunk),
                                     noise_r.split(chunk), phase.split(chunk)):
            result = sample(model, bh, bb, nh, nr, steps, gain, guide_band=guide_band,
                            hidden=interleaved_mask(p) if masked else None)
            samples.append(result)
        rs, hs = (torch.cat(part) for part in zip(*samples))
        predictions.append(base + rs * saved['rms'])
        histories.append(hs * saved['scale'] + saved['mean'])
    return torch.stack(predictions), torch.stack(histories)


def baseline(seed, device, h, b):
    model, mean, scale, checksum = load_simple(seed, device)
    with torch.no_grad():
        pred = b + correction(model, h, h, b, mean, scale)
    return pred, checksum


def validation(out, device, seed, variant):
    h, b, y, _ = read_cache(out, device, 'selection')
    noises = paths(h, CFG['validation_sampling_seed'])
    _, band = variant_options(variant)
    simple, checksum = baseline(seed, device, h, b)
    rows = []
    for update in CFG['updates']:
        path = out / f'{variant}-{seed}-{update}.pt'
        model, saved = load_joint(path, device)
        for steps in CFG['sample_steps']:
            for gain in CFG['guide_gains']:
                pred, recon = predict(model, saved, h, b, noises, steps, gain, band)
                rows.append({'update': update, 'steps': steps, 'gain': gain,
                             'single_mse': (pred[0] - y).square().mean().item(),
                             'mean4_mse': (pred.mean(0) - y).square().mean().item(),
                             'history_single_mse': (recon[0] - h).square().mean().item(),
                             'history_mean4_mse': (recon.mean(0) - h).square().mean().item()})
    # Freeze the joint checkpoint and number of steps using only the unguided arm.
    control = min((row for row in rows if row['gain'] == 0), key=lambda row: row['mean4_mse'])
    pair = [row for row in rows if (row['update'], row['steps']) == (control['update'], control['steps'])]
    selected = min(pair, key=lambda row: row['mean4_mse'])
    nonzero = min((row for row in pair if row['gain'] > 0), key=lambda row: row['mean4_mse'])
    lock = {'variant': variant, 'seed': seed, 'path': f"{variant}-{seed}-{control['update']}.pt",
            'control': control, 'selected': selected, 'nonzero': nonzero,
            'protocol_sha256': digest(HERE / 'protocol.json'),
            'selection_data_sha256': digest(out / 'selection.json'),
            'native_mse': (b - y).square().mean().item(), 'simple_mse': (simple - y).square().mean().item(),
            'simple_sha256': checksum, 'trials': rows}
    lock['model_sha256'] = digest(out / lock['path'])
    save_json(out / f'{variant}-{seed}-lock.json', lock)
    print({key: lock[key] for key in ('variant', 'seed', 'native_mse', 'simple_mse',
                                     'control', 'selected', 'nonzero')}, flush=True)


def diagnose(out, device, seed, variant):
    h, b, truth, cases = read_cache(out, device, 'selection')
    lock = json.loads((out / f'{variant}-{seed}-lock.json').read_text())
    model, saved = load_joint(out / lock['path'], device)
    masked, band = variant_options(variant)
    observed = (h - saved['mean']) / saved['scale']
    base = (b - saved['mean']) / saved['scale']
    noise_h, noise_r, phase = paths(h, CFG['validation_sampling_seed'])[0]
    hidden = interleaved_mask(phase) if masked else None
    rows = []

    def inspect(index, level, observed_s, state, level_tensor, recon, residual, gradient):
        # Oracle diagnostic only. It sees future truth outside the deployment sampler API.
        loss = per_case_mse(b + residual * saved['rms'] - truth)
        oracle = torch.autograd.grad(loss.sum(), state)[0]
        g, d = gradient.flatten(1), oracle.flatten(1)
        cos = (g * d).sum(1) / (g.norm(dim=1) * d.norm(dim=1)).clamp_min(1e-20)
        with torch.no_grad():
            shuffled, _ = model(observed_s, state.roll(1, dims=0), base, level_tensor)
            a, _ = coefficients(level_tensor)
            proxy = observed_s / a
            vector = {'gradient_rms': g.square().mean(1).sqrt(),
                      'oracle_cosine': cos, 'normalized_history_mse': per_case_mse(recon - observed),
                      'noisy_observation_copy_mse': per_case_mse(proxy - observed),
                      'shuffling_future_changes_history_rms': per_case_mse(shuffled - recon).sqrt(),
                      'clean_future_mse': loss}
            vector = {key: v.tolist() for key, v in vector.items()}
        for i, case in enumerate(cases):
            rows.append({'file': case['file'], 'start': case['start'], 'step': index,
                         'diffusion_time': level, **{key: value[i] for key, value in vector.items()}})
    sample(model, observed, base, noise_h, noise_r, lock['control']['steps'], inspect=inspect,
           guide_band=band, hidden=hidden)
    save_json(out / f'{variant}-{seed}-gradient.json', rows)


def cli():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('prepare', 'fit', 'validate', 'diagnose'))
    parser.add_argument('out', type=Path)
    parser.add_argument('--variant', choices=CFG['variants'], default='joint')
    parser.add_argument('--seed', type=int, choices=CFG['training_seeds'], default=42)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--data', type=Path)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    args4 = args.out, args.device, args.seed, args.variant
    if args.mode == 'prepare':
        if args.data is None:
            parser.error('--data is required to prepare the fit and selection caches')
        for role in ('fit', 'selection'):
            prepare(args.data, args.out, args.device, role)
    elif args.mode == 'fit':
        fit(*args4)
    elif args.mode == 'validate':
        validation(*args4)
    else:
        diagnose(*args4)


if __name__ == '__main__':
    cli()
