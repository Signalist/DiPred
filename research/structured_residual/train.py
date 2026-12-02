import math
import time

import torch

from .core import ARMS, CONFIG, Corrector, WINDOW, correction, sha
from .data import policy_cache
from .spectrum import describe, regularizer


def orders(seed, count, shuffled, device):
    if not shuffled:
        return [torch.arange(WINDOW, device=device)] * count
    generator = torch.Generator().manual_seed(seed)
    paths = []
    for _ in range(count):
        while True:
            # Fix endpoints to preserve every physical frame's participation count.
            path = torch.cat((torch.tensor([0]), torch.randperm(WINDOW - 2, generator=generator) + 1,
                              torch.tensor([WINDOW - 1])))
            if path.diff().abs().min() > 1:
                paths.append(path.to(device))
                break
    return paths


def batches(seed, rows, steps):
    generator = torch.Generator().manual_seed(seed)
    batch_size = CONFIG['train_batch']
    shuffled = []
    while len(shuffled) < steps:
        order = torch.randperm(rows, generator=generator)
        shuffled.extend(order.split(batch_size))
    return shuffled[:steps]


def inputs(cache, ids):
    initial, history, base, target, cases = cache
    return initial[cases[ids]], history[ids], base[ids], target[ids]


def objective(delta, target, scale, kind, coefficient, order):
    data = (delta / scale - target).square().mean()
    if not coefficient:
        return data, data, data.new_zeros(()), data.new_zeros(())
    structure, valid = regularizer(delta, kind, order)
    return data + coefficient * structure, data, structure, valid


def gradient_norm(gradient):
    return torch.stack([g.detach().square().sum() for g in gradient if g is not None]).sum().sqrt()


def calibrate(model, cache, mean, scale, kind, shuffled, seed):
    measurements = []
    active = []
    calibration_batches = batches(seed + 9241, len(cache[1]), 8)
    for ids, order in zip(calibration_batches, orders(seed + 4183, len(calibration_batches), shuffled, mean.device)):
        initial, history, base, target = inputs(cache, ids.to(mean.device))
        delta = correction(model, initial, history, base, mean, scale)
        _, data, structure, valid = objective(delta, target, scale, kind, 1., order)
        data_norm = gradient_norm(torch.autograd.grad(data, tuple(model.parameters()), retain_graph=True))
        structure_norm = gradient_norm(torch.autograd.grad(structure, tuple(model.parameters())))
        measurements.append(torch.stack([data_norm, structure_norm]))
        active.append(torch.as_tensor(valid, device=mean.device))
    measurements = torch.stack(measurements)
    data_norm, structure_norm = measurements.mean(0).tolist()
    if not math.isfinite(structure_norm) or structure_norm < 1e-12:
        raise RuntimeError(f'{kind} has no finite calibrating gradient: {measurements.tolist()}')
    return data_norm / structure_norm, {
        'batch_grad_norms_data_structure': measurements.tolist(),
        'batch_valid': torch.stack(active).tolist(),
    }


def fit_stage(model, opt, cache, mean, scale, seed, steps, kind=None, shuffled=False, coefficient=0.):
    model.train()
    track = torch.zeros(6, device=mean.device)
    blocks = []
    batch_list = batches(seed, len(cache[1]), steps)
    paths = orders(seed + 673, steps, shuffled, mean.device)
    for index, (ids, order) in enumerate(zip(batch_list, paths), start=1):
        initial, history, base, target = inputs(cache, ids.to(mean.device))
        opt.zero_grad(set_to_none=True)
        delta = correction(model, initial, history, base, mean, scale)
        loss, data, structure, valid = objective(delta, target, scale, kind, coefficient, order)
        loss.backward()
        grad = torch.nn.utils.clip_grad_norm_(model.parameters(), CONFIG['gradient_clip'], error_if_nonfinite=True)
        opt.step()
        track += torch.stack([loss.detach(), data.detach(), structure.detach(),
                              torch.as_tensor(valid, device=mean.device), grad.detach(), delta.detach().square().mean()])
        if index % 100 == 0 or index == steps:
            block_steps = min(index, 100) if index % 100 == 0 else index % 100
            blocks.append(dict(zip(('loss', 'data', 'structure', 'coverage', 'gradient_norm', 'correction_mse'),
                                   (track / block_steps).tolist())))
            track.zero_()
    with torch.no_grad():
        cfg = CONFIG
        _, stats = describe(delta.detach().transpose(1, 2), cfg['patch'], cfg['stride'], cfg['rank'])
        final_spectrum = {key: val.float().mean().item() for key, val in stats.items()}
    return {'100_step_blocks': blocks, 'last_batch_spectrum': final_spectrum}


def optimizer(model):
    return torch.optim.AdamW(model.parameters(), lr=CONFIG['learning_rate'], weight_decay=CONFIG['weight_decay'])


def warmup(native, family, seed, cache, mean, scale, steps):
    torch.manual_seed(seed)
    model = Corrector(family).to(mean.device)
    opt = optimizer(model)
    history = fit_stage(model, opt, cache, mean, scale, seed, steps)
    return {'model': model.state_dict(), 'optimizer': opt.state_dict(), 'log': history}


def train_arm(native, arm, seed, ratio, cases, mean, scale, warm_path, out, score, smoke=False):
    family, kind, shuffled = ARMS[arm]
    torch.manual_seed(seed)
    model = Corrector(family).to(mean.device)
    opt = optimizer(model)
    start = torch.load(warm_path, map_location=mean.device)
    model.load_state_dict(start['model'])
    opt.load_state_dict(start['optimizer'])
    coefficient = 0.
    device = mean.device
    torch.cuda.reset_peak_memory_stats(device)
    start_time = time.monotonic()
    history = []
    values = [[2, 12], [2, 12]] if smoke else CONFIG['stages']
    for stage, (depth, steps) in enumerate(values):
        tick = time.monotonic()
        calls = native.calls
        model.eval()
        cache = policy_cache(native, model, cases, depth, mean, scale)
        torch.cuda.synchronize(device)
        cache_time = time.monotonic() - tick
        calibration = None
        if stage == 0 and ratio:
            factor, calibration = calibrate(model, cache, mean, scale, kind, shuffled, seed)
            coefficient = factor * ratio
        step_start = time.monotonic()
        training = fit_stage(model, opt, cache, mean, scale, seed + 1001 * (stage + 1), steps,
                             kind, shuffled, coefficient)
        receipt = {
            'depth': depth, 'steps': steps, 'cache_rows': len(cache[1]), 'native_calls': native.calls - calls,
            'cache_seconds': cache_time, 'optimization_seconds': time.monotonic() - step_start,
            'calibration': calibration, 'training': training,
        }
        del cache
        receipt['development_mse200'] = score(model)
        history.append(receipt)
        print(f'{arm} seed {seed} ratio {ratio} stage {stage + 1}: {receipt["development_mse200"]:.8g}', flush=True)
    path = out / 'model.pt'
    torch.save({'family': family, 'model': model.state_dict(), 'mean': mean.cpu(), 'scale': scale.cpu()}, path)
    record = {
        'arm': arm, 'seed': seed, 'requested_gradient_ratio': ratio, 'lambda': coefficient,
        'parameters': sum(p.numel() for p in model.parameters()),
        'warmup_sha256': sha(warm_path), 'warmup': start['log'], 'stages': history,
        'seconds': time.monotonic() - start_time, 'peak_cuda_bytes': torch.cuda.max_memory_allocated(device),
        'weight_sha256': sha(path),
    }
    return model, record
