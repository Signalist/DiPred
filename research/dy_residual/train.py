"""Train SimpleRes and four I/F branches on one cache and seal the selected weights."""

import argparse
import os
import time
from pathlib import Path

import torch

from ..residual_20to20.forecast import TRAINING
from ..structured_residual.core import CONFIG, Corrector, WINDOW
from ..structured_residual.train import batches
from reliability.backbone import configure
from .data import (CFG, HERE, digest, normalization, normalized, pilot_rows, prepare,
                   read_cache, read_json, save_json, save_torch, sync)
from .model import ResidualIF

METHODS = tuple(CFG['primary_schedules'])


def residual(model, history, base, schedule):
    if isinstance(model, Corrector):
        return model(history, history, base)
    return model(history, base, schedule)


def schedule_for(method):
    name = CFG['primary_schedules'][method]
    return CFG['schedules'].get(name)


def field_mse(base, correction, truth):
    # Retain the pdf evaluator's physical per-window, per-lead, per-channel MSE.
    return (base + correction - truth).square().mean((-2, -1)).transpose(1, 2)


@torch.no_grad()
def valid_mse(model, values, mean, scale, schedule, oracle=False):
    y = []
    for h, b, truth in zip(*(x.split(8) for x in values)):
        h_normal, b_normal, target = normalized((h, b, truth), mean, scale)
        if oracle:
            context = model.interpolator.encode(h_normal, b_normal)
            delta = model.interpolator.trajectory(context, target[:, :, -1])
        else:
            delta = residual(model, h_normal, b_normal, schedule)
        y.append(field_mse(b, delta * scale, truth))
    errors = torch.cat(y).double()
    return errors[:, :WINDOW - 1].mean().item() if oracle else errors.mean().item()


def training_loss(model, mode, history, base, target, sample, schedule):
    if mode == 'A':
        lead = torch.randint(1, WINDOW, (len(base),), generator=sample).to(base.device)
        label = target[torch.arange(len(base), device=base.device), :, lead - 1]
        context = model.interpolator.encode(history, base)
        estimate = model.interpolator.frame(context, target[:, :, -1], lead)
        return (estimate - label).square().mean()
    if mode == 'B':
        lead = torch.randint(0, WINDOW - 1, (len(base),), generator=sample).to(base.device)
        endpoint = target[:, :, -1]
        first, second = model.lookahead(history, base, endpoint, lead)
        return 0.5 * ((first - endpoint).square().mean() + (second - endpoint).square().mean())
    estimate = residual(model, history, base, schedule)
    return (estimate - target).square().mean()


def fit_steps(model, mode, data, epochs, steps, optimizer, sample, device, schedule, tag):
    model.train()
    params = tuple(p for p in model.parameters() if p.requires_grad)
    total = torch.zeros(2, device=device)
    log = []
    seen = count = 0
    sync(device)
    start = time.perf_counter()
    for step in range(1, steps + 1):
        ids = next(epochs).to(device)
        seen += len(ids)
        inputs = [x[ids] for x in data]
        optimizer.zero_grad(set_to_none=True)
        loss = training_loss(model, mode, *inputs, sample, schedule)
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(params, CONFIG['gradient_clip'], error_if_nonfinite=True)
        optimizer.step()
        total += torch.stack((loss.detach(), norm))
        count += 1
        if step % 100 == 0 or step == steps:
            mse, grad = (total / count).tolist()
            log.append({'step': step, 'loss': mse, 'grad_norm': grad})
            print(tag, f'{step}/{steps}', f'loss={mse:.8g}', f'grad={grad:.8g}', flush=True)
            total.zero_()
            count = 0
    sync(device)
    return {'seconds': time.perf_counter() - start, 'steps': steps, 'windows_seen': seen, 'trace': log}


def optimizer_for(model):
    return torch.optim.AdamW((p for p in model.parameters() if p.requires_grad),
                             lr=TRAINING['optimizer_lr'], weight_decay=CONFIG['weight_decay'])


def parameters(model):
    return sum(p.numel() for p in model.parameters())


def weight_state(out, name, model, mean, scale):
    path = out / f'{name}.pt'
    save_torch(path, {'model': model.state_dict(), 'mean': mean.cpu(), 'scale': scale.cpu()})
    return digest(path)


def load_model(path, method, device):
    state = torch.load(path, map_location=device)
    model = (Corrector('C') if method == 'SimpleRes' else ResidualIF()).to(device)
    model.load_state_dict(state['model'])
    return model.eval(), state['mean'], state['scale']


def fit_seed(out, seed, device, pilot=False):
    budget = CFG['pilot' if pilot else 'formal']
    a_steps, b_steps = budget['interpolator_steps'], budget['lookahead_steps']
    candidates = budget['continuation_candidates']
    train_all, fit_receipt = read_cache(out, 'fit', device)
    valid_all, valid_receipt = read_cache(out, 'selection', device)
    target = out / ('pilot' if pilot else 'formal') / str(seed)
    target.mkdir(parents=True, exist_ok=True)
    receipts = {}
    for role, values, receipt in [('fit', train_all, fit_receipt), ('selection', valid_all, valid_receipt)]:
        cases = receipt['cases']
        rows = pilot_rows(cases, role) if pilot else list(range(len(cases)))
        receipts[role] = {'cache_sha256': receipt['cache_sha256'], 'windows': len(rows),
                          'cases': [{'file': cases[i]['file'], 'start': cases[i]['start']} for i in rows]}
        if role == 'fit':
            train = tuple(x[rows] for x in values)
        else:
            valid = tuple(x[rows] for x in values)
    mean, scale = normalization(train[0], train[2])
    data = normalized(train, mean, scale)
    train_sources = {name: digest(HERE / name) for name in ('protocol.json', 'data.py', 'model.py', 'train.py')}

    def run_steps(model, mode, steps, stream_seed, opt, schedule, name):
        stream = iter(batches(stream_seed, len(data[0]), steps))
        lead = torch.Generator().manual_seed(stream_seed + 242)
        return fit_steps(model, mode, data, stream, steps, opt, lead, device, schedule, f'{seed} {name}')

    torch.manual_seed(seed)
    dy = ResidualIF().to(device)
    dy.forecaster.requires_grad_(False)
    a = run_steps(dy, 'A', a_steps, seed, optimizer_for(dy), None, 'A')
    a['checkpoint_sha256'] = weight_state(target, 'stage-A', dy, mean, scale)
    a['validation_oracle_intermediate_mse'] = valid_mse(dy.eval(), valid, mean, scale, None, oracle=True)

    dy.forecaster.requires_grad_(True)
    dy.interpolator.requires_grad_(False)
    b = run_steps(dy, 'B', b_steps, seed + 1, optimizer_for(dy), None, 'B')
    b['checkpoint_sha256'] = weight_state(target, 'stage-B', dy, mean, scale)
    b['validation_deployed_mse20'] = valid_mse(dy.eval(), valid, mean, scale, schedule_for('DY-endpoint'))
    initial = torch.load(target / 'stage-B.pt', map_location=device)['model']
    print(seed, 'A oracle mid MSE', a['validation_oracle_intermediate_mse'],
          'B deployment MSE', b['validation_deployed_mse20'], flush=True)
    receipt = {'seed': seed, 'pilot': pilot, 'code': train_sources, 'datasets': receipts,
               'mean': mean.flatten().tolist(), 'scale': scale.flatten().tolist(),
               'training_batch': CONFIG['train_batch'], 'optimizer_lr': TRAINING['optimizer_lr'],
               'weight_decay': CONFIG['weight_decay'], 'gradient_clip': CONFIG['gradient_clip'],
               'stage_A': a, 'stage_B': b, 'methods': {}}
    for method in METHODS:
        primary = schedule_for(method)
        if method == 'SimpleRes':
            torch.manual_seed(seed)
            model = Corrector('C').to(device)
            warm = []
            opt = optimizer_for(model)
            for phase, steps in enumerate((a_steps, b_steps)):
                warm.append(run_steps(model, 'path', steps, seed + phase, opt, None, f'{method} warm {phase + 1}'))
            mode = 'path'
        else:
            model = ResidualIF().to(device)
            model.load_state_dict(initial)
            frozen = method in ('DY-endpoint', 'DY-path-frozen-I')
            model.interpolator.requires_grad_(not frozen)
            warm = [a, b]
            mode = 'B' if method == 'DY-endpoint' else 'path'
        opt = optimizer_for(model)  # Same reset at the fork boundary for all arms.
        total = candidates[-1]
        stream = iter(batches(seed + 1103, len(data[0]), total))
        draw = torch.Generator().manual_seed(seed + 1345)
        scores = []
        previous = 0
        for step in candidates:
            trace = fit_steps(model, mode, data, stream, step - previous, opt, draw, device,
                              primary, f'{seed} {method} to {step}')
            score = valid_mse(model.eval(), valid, mean, scale, primary)
            label = f'{method}-{step}'
            checksum = weight_state(target, label, model, mean, scale)
            scores.append({'extra_step': step, 'validation_mse20': score, 'name': label,
                           'sha256': checksum, **trace})
            previous = step
            print(seed, method, 'validation MSE', step, score, flush=True)
        if method in ('DY-endpoint', 'DY-path-frozen-I'):
            assert all(torch.equal(value, initial[f'interpolator.{key}'])
                       for key, value in model.interpolator.state_dict().items())
        chosen = min(scores, key=lambda row: (row['validation_mse20'], row['extra_step']))
        all_stages = warm + scores
        receipt['methods'][method] = {
            'fork_sha256': None if method == 'SimpleRes' else b['checkpoint_sha256'],
            'candidates': scores, 'selected': chosen['name'], 'sha256': chosen['sha256'],
            'parameters': parameters(model), 'trainable_fork_parameters': sum(
                p.numel() for p in model.parameters() if p.requires_grad),
            'pretraining': warm if method == 'SimpleRes' else ['stage_A', 'stage_B'],
            'seconds': sum(stage['seconds'] for stage in all_stages),
            'optimizer_steps': sum(stage['steps'] for stage in all_stages),
            'windows_seen': sum(stage['windows_seen'] for stage in all_stages),
            'selected_checkpoint_steps': a_steps + b_steps + chosen['extra_step'],
        }
    save_json(target / 'fit.json', receipt)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('prepare', 'pilot', 'fit'))
    parser.add_argument('out', type=Path)
    parser.add_argument('--data', type=Path, default=os.getenv('DIPRED_DATA_ROOT'))
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--seed', type=int, choices=CFG['seed_order'])
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    configure()
    torch.use_deterministic_algorithms(True)
    if args.action == 'prepare':
        if args.data is None:
            parser.error('--data or DIPRED_DATA_ROOT is required')
        for role in ('fit', 'selection'):
            prepare(args.out, args.data, role, args.device)
    elif args.action == 'pilot':
        fit_seed(args.out, CFG['seed_order'][0], args.device, pilot=True)
    else:
        for seed in (CFG['seed_order'] if args.seed is None else [args.seed]):
            fit_seed(args.out, seed, args.device)


if __name__ == '__main__':
    main()
