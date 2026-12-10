"""Fit a preregistered placement screen and matched full runs."""
import argparse
import csv
import gzip
import io
import json
from pathlib import Path

import numpy as np
import torch

from research.residual_20to20.data import digest, roles
from research.structured_residual.core import configure
from research.structured_residual.train import batches
from .losses import ARMS, PROTOCOL as P, penalty, physical_patches, signature
from .model import PositionCorrector


def publish_json(path, value):
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    temporary.replace(path)


def artifacts(cache, device):
    fit_path, val_path = (cache / f'{r}.pt' for r in ('fit', 'selection'))
    fit, val = (torch.load(path, map_location=device) for path in (fit_path, val_path))
    for role, record in (('fit', fit), ('selection', val)):
        if {x['file'] for x in record['cases']} != {x['file'] for x in roles()[role]}:
            raise ValueError(f'Trajectory mismatch in {role}')
    audit_path = cache / 'ablation/protocol.json'
    audit = json.loads(audit_path.read_text())
    hashes = {f'{k}_sha256': digest(path) for k, path in
              [('fit', fit_path), ('selection', val_path), ('replay', cache / 'replay_audit.json')]}
    if any(audit[k] != hashes[k] for k in ('fit_sha256', 'selection_sha256')):
        raise ValueError('The cohort differs from the frozen pdf research')
    codec_path = cache / 'archive/codec/42/reconstruction.pt'
    codec = torch.load(codec_path, map_location=device)
    manifest_path = Path('research/residual_20to20/results/manifest.json')
    manifest = json.loads(manifest_path.read_text())
    expected = manifest['archives']['models.tar.gz']['members']['codec/42/reconstruction.pt']
    hashes['codec_sha256'] = digest(codec_path)
    if hashes['codec_sha256'] != expected:
        raise ValueError('Frozen residual codec hash mismatch')
    train = torch.cat([fit['history'], fit['truth']], dim=2)
    mean = train.mean((0, 2, 3, 4), keepdim=True)
    scale = train.std((0, 2, 3, 4), keepdim=True)
    rms = (fit['truth'] - fit['base']).square().mean().sqrt()
    return fit, val, (codec, mean, scale, rms), hashes


@torch.no_grad()
def target_cache(model, fit):
    residual = fit['truth'] - fit['base']
    targets = {}
    for name, process in [('teacher', model.teacher), ('P3-spectrum', physical_patches),
                          ('P4-spectrum', physical_patches)]:
        src = fit['truth'] if name.startswith('P4') else residual
        targets[name] = torch.cat([signature(process(chunk)) for chunk in src.split(8)])
    return targets


def losses(model, ids, fit, targets, arm):
    history, base, truth = (fit[k][ids] for k in ('history', 'base', 'truth'))
    delta, z1, z2 = model(history, base, features=True)
    residual = truth - base
    remaining = residual - delta
    mse = (remaining / model.scale).square().mean()
    if arm == 'B':
        with torch.no_grad():
            _, structure = penalty(physical_patches(delta), 'tail')
        return mse, None, remaining.square().mean().detach(), structure
    position, kind = ARMS.get(arm, (2, 'time'))
    if position <= 2:
        field = (z1, z2)[position-1]
    else:
        field = physical_patches({3: delta, 4: base + delta, 5: remaining}[position])
    target = targets.get('teacher' if arm.endswith('teacher') else arm)
    svd, structure = penalty(field, kind, None if target is None else target[ids])
    if kind == 'time':
        with torch.no_grad():
            _, structure = penalty(field, 'tail')
    return mse, svd, remaining.square().mean().detach(), structure


def inner(grads, other):
    return sum(((a*b).sum() for a,b in zip(grads, other)), grads[0].new_zeros(()))


def similarity(grads, other):
    term = inner(grads, other)
    norm_a, norm_b = inner(grads, grads).sqrt(), inner(other, other).sqrt()
    denom = norm_a * norm_b
    return norm_a, norm_b, term / denom.clamp_min(1e-24)


def diagnostic(mse_grad, svd_grad, names):
    common = [(a,b,n) for a,b,n in zip(mse_grad,svd_grad,names) if a is not None and b is not None]
    a, b, _ = zip(*common)
    norm_a, norm_b, cos = similarity(a, b)
    output = {'mse_grad_norm': inner(tuple(x for x in mse_grad if x is not None),
                                   tuple(x for x in mse_grad if x is not None)).sqrt(),
              'common_mse_grad_norm': norm_a, 'svd_grad_norm': norm_b, 'cosine': cos}
    grouped = {}
    for x,y,name in common:
        grouped.setdefault(name.rsplit('.', 1)[0], []).append((x,y))
    for layer, gradients in grouped.items():
        g, h = zip(*gradients)
        ga, gb, cosine = similarity(g,h)
        output[f'{layer}/cosine'] = cosine
        output[f'{layer}/mse_norm'] = ga
        output[f'{layer}/svd_norm'] = gb
        output[f'{layer}/conflict'] = (cosine < 0).float()
    return output


def gradients(mse, svd, params, names):
    g = torch.autograd.grad(mse, params, retain_graph=svd is not None, allow_unused=True)
    if svd is None:
        usable = tuple(x for x in g if x is not None)
        return g, tuple(None for _ in g), {'mse_grad_norm': inner(usable, usable).sqrt()}
    h = torch.autograd.grad(svd, params, allow_unused=True)
    return g, h, diagnostic(g, h, names)


def python_values(values):
    scalars, spectra = {}, {}
    for name, value in values.items():
        if value.ndim:
            spectra[name] = value.detach().cpu().tolist()
        else:
            scalars[name] = value.detach()
    converted = dict(zip(scalars, torch.stack(tuple(scalars.values())).detach().cpu().tolist()))
    return {**converted, **spectra}


@torch.no_grad()
def validation(model, val, detail=False):
    delta = model(val['history'], val['base'])
    residual = val['truth'] - val['base']
    after = (residual-delta).square().mean((-2,-1))
    if not detail:
        return after.mean(), ((residual-delta)/model.scale).square().mean()
    sq = delta.square().mean((-2,-1))
    cross = (delta*residual).mean((-2,-1))
    before = residual.square().mean((-2,-1))
    return after.mean(), {'mse': after.cpu().tolist(), 'native': before.cpu().tolist(),
                          'q': sq.cpu().tolist(), 'a': cross.cpu().tolist()}


def optimize(model, opt, fit, val, targets, seed, arm, weight, ratio, steps, mode, cap):
    names, params = zip(*[(n,x) for n,x in model.named_parameters() if x.requires_grad])
    trace = []
    order_seed = seed if mode == 'warm' else seed + 1103
    for i, ids in enumerate(batches(order_seed, len(fit['history']), steps), 1):
        ids = ids.to(model.mean.device)
        opt.zero_grad(set_to_none=True)
        mse, svd, phys, spec = losses(model, ids, fit, targets, arm)
        g, h, stats = gradients(mse, svd, params, names)
        if mode == 'projected':
            allowed = [(a,b) for a,b in zip(g,h) if a is not None and b is not None]
            a,b = zip(*allowed)
            projection = inner(a,b).clamp_max(0.) / inner(a,a).clamp_min(1e-24)
            h = tuple(None if y is None else y - projection*x for x,y in zip(g,h))
        for p, a, b in zip(params,g,h):
            p.grad = a if b is None else a + weight*b
        before = torch.nn.utils.clip_grad_norm_(params, P['gradient_clip'])
        vals = {'training_mse': mse, 'training_physical_mse': phys, 'clip_before': before,
                'clip_after': before.clamp_max(P['gradient_clip']), **stats, **spec}
        if svd is not None:
            vals.update(svd_loss=svd, weighted_svd_loss=svd*weight, total_loss=mse+svd*weight,
                        weighted_svd_grad_norm=stats['svd_grad_norm']*weight,
                        actual_ratio=stats['svd_grad_norm']*weight/stats['common_mse_grad_norm'].clamp_min(1e-12))
        else:
            vals.update(total_loss=mse)
        val_mse, normalized = validation(model, val)
        vals['validation_physical_mse_pre_update'] = val_mse
        vals['validation_mse_pre_update'] = normalized
        if svd is not None:
            applied = tuple(x for x in h if x is not None)
            applied_norm = inner(applied, applied).sqrt()
            vals['weighted_applied_svd_grad_norm'] = applied_norm*weight
            vals['applied_ratio'] = applied_norm*weight/stats['common_mse_grad_norm'].clamp_min(1e-12)
        row = {'step': i, 'epoch': (i-1)//int(np.ceil(len(fit['history'])/8))+1, 'lr': opt.param_groups[0]['lr'],
               'lambda': weight, 'rho': ratio, **python_values(vals)}
        finite = all(np.isfinite(value).all() for value in row.values() if value is not None)
        pressure = cap is not None and row['clip_before'] > cap
        row['status'] = 'nonfinite' if not finite else ('exploded' if pressure else 'ok')
        row['clipped'] = int(row['clip_before'] > P['gradient_clip'])
        trace.append({key: value if value is None or isinstance(value,str) or np.isfinite(value).all() else None for key,value in row.items()})
        if not finite or pressure:
            break
        opt.step()
    val_mse, detail = validation(model, val, detail=True)
    return trace, float(val_mse), detail


def calibration(model, fit, targets, seed, arm):
    names, params = zip(*[(n,x) for n,x in model.named_parameters() if x.requires_grad])
    records = []
    for i, ids in enumerate(batches(seed + 1654, len(fit['history']), P['calibration_batches']), 1):
        mse, svd, _, spec = losses(model, ids.to(model.mean.device), fit, targets, arm)
        _, _, values = gradients(mse, svd, params, names)
        record = python_values({'mse_loss': mse, 'svd_loss': svd, **values, **spec})
        records.append({'batch': i, 'fit_indices': ids.tolist(), **record})
    a, b = (float(np.mean([row[k] for row in records])) for k in ('common_mse_grad_norm','svd_grad_norm'))
    return a/(b+1e-12), records


def write_trace(path, rows):
    keys = list(dict.fromkeys(k for r in rows for k in r))
    temporary = path.with_suffix('.tmp')
    with temporary.open('wb') as raw, gzip.GzipFile(fileobj=raw, mode='wb', mtime=0) as zipped:
        with io.TextIOWrapper(zipped, encoding='utf-8', newline='') as out:
            writer = csv.DictWriter(out, fieldnames=keys)
            writer.writeheader()
            for row in rows:
                writer.writerow({k: json.dumps(v) if isinstance(v,list) else v for k,v in row.items()})
    temporary.replace(path)


def save_run(out, model, trace, receipt):
    name = receipt['id']
    weights = out / 'weights' / f'{name}.pt'
    trace_path = out / 'traces' / f'{name}.csv.gz'
    torch.save({'model': model.state_dict()}, weights)
    write_trace(trace_path, [{**{k:receipt[k] for k in ('id','seed','arm','mode')}, **row} for row in trace])
    receipt.update(weights_sha256=digest(weights), trace_sha256=digest(trace_path),
                   steps_written=len(trace), status=trace[-1]['status'])
    publish_json(out/'receipts'/f'{name}.json', receipt)


def known(out, name):
    receipt = out/'receipts'/f'{name}.json'
    if not receipt.exists():
        return False
    meta = json.loads(receipt.read_text())
    for kind, path in [('weights',out/'weights'/f'{name}.pt'),('trace',out/'traces'/f'{name}.csv.gz')]:
        if digest(path) != meta[f'{kind}_sha256']:
            raise ValueError(f'Resume hash mismatch: {path}')
    return True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('smoke','screen','extended','full'))
    parser.add_argument('cache', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--device', default='cuda')
    args = parser.parse_args()
    configure()
    out = args.output
    for d in ('weights','receipts','traces','warm','calibration'):
        (out/d).mkdir(parents=True, exist_ok=True)
    fit, val, setup, hashes = artifacts(args.cache, args.device)
    lock = {**hashes, 'device': args.device, 'torch': str(torch.__version__),
            'sources': {k.name: digest(k) for k in
                        [Path(__file__),Path(__file__).with_name('losses.py'),Path(__file__).with_name('model.py'),
                         Path(__file__).with_name('protocol.json')]}}
    destination = out/'run.json'
    if destination.exists() and json.loads(destination.read_text()) != lock:
        raise ValueError('Existing run has different sources, device or data')
    publish_json(destination, lock)
    if args.stage == 'full':
        plan = json.loads((out/'selected.json').read_text())
        if plan['run_sha256'] != digest(destination):
            raise ValueError('Full-training plan belongs to another run')
        arms = plan['arms']
        seeds = P['seeds']
    elif args.stage == 'extended':
        plan = json.loads((out/'extension.json').read_text())
        if plan['run_sha256'] != digest(destination):
            raise ValueError('Boundary scan belongs to another run')
        arms = plan['arms']
        seeds = [P['screen_seed']]
    elif args.stage == 'smoke':
        arms = [('B',0,'rho'), ('P1-sub',.03,'rho'), ('P2-teacher',.03,'rho'), ('P4-spectrum',.03,'rho'),
                ('P5-energy',.03,'rho')]
        seeds = [P['screen_seed']]
    else:
        arms = [('B',0.,'rho')]
        arms.extend((k,r,'rho') for k in ARMS for r in P['rho'] if r)
        arms.extend((k,r,'fixed') for k in ARMS for r in P['fixed_lambda'])
        seeds = [P['screen_seed']]
    for seed in seeds:
        torch.manual_seed(seed)
        model = PositionCorrector(*setup).to(args.device)
        targets = target_cache(model, fit)
        opt_fn = lambda: torch.optim.AdamW([x for x in model.parameters() if x.requires_grad],
                                            lr=P['lr'], weight_decay=P['weight_decay'])
        warm = out/'warm'/f'{seed}.pt'
        if not warm.exists():
            opt = opt_fn()
            size = 2 if args.stage == 'smoke' else P['warm_steps']
            trace, score, detail = optimize(model,opt,fit,val,targets,seed,'B',0.,0.,size,'warm',None)
            save_run(out,model,trace,{'id':f'warm.{seed}','arm':'B','seed':seed,'mode':'warm',
                                     'validation_mse':score,'validation':detail})
            torch.save({'model': model.state_dict(), 'optimizer': opt.state_dict()}, warm)
        initial = torch.load(warm, map_location=args.device)
        calibrations = {}
        for arm, level, mode in arms:
            name = f'{args.stage}.{seed}.{arm}.{mode}.{level:g}'
            if known(out,name):
                continue
            model.load_state_dict(initial['model'])
            opt = opt_fn()
            # Reload optimizer tensors to avoid aliasing the common warmed moments.
            opt.load_state_dict(torch.load(warm,map_location=args.device)['optimizer'])
            if arm != 'B' and arm not in calibrations:
                cal_path = out/'calibration'/f'{seed}.{arm}.json'
                if cal_path.exists():
                    cal_data = json.loads(cal_path.read_text())
                else:
                    factor, records = calibration(model,fit,targets,seed,arm)
                    cal_data = {'multiplier':factor,'records':records,'warm_sha256':digest(warm)}
                    publish_json(cal_path,cal_data)
                if cal_data['warm_sha256'] != digest(warm):
                    raise ValueError('Calibration warmup identity changed')
                calibrations[arm] = cal_data['multiplier']
            weight = level if mode == 'fixed' else level * calibrations.get(arm,0.)
            ratio = None if mode == 'fixed' else level
            size = (2 if args.stage=='smoke' else P['pressure_steps'] if mode=='fixed' else
                    P['screen_steps'] if args.stage in ('screen','extended') else P['full_steps'])
            cap = P['pressure_explosion_norm'] if mode=='fixed' else None
            trace, score, detail = optimize(model,opt,fit,val,targets,seed,arm,weight,ratio,size,mode,cap)
            receipt = {'id':name, 'seed':seed, 'arm':arm, 'mode':mode, 'rho':ratio, 'lambda':weight,
                       'planned_steps':size, 'validation_mse':score, 'validation':detail,
                       'warm_sha256':digest(warm), 'run_sha256':digest(destination)}
            save_run(out,model,trace,receipt)
            print(name, f'{score:.9g}', trace[-1]['status'], flush=True)


if __name__ == '__main__':
    main()
