"""Check published Corrector parameter participation on real fitting windows."""
import argparse
import json
from pathlib import Path

import torch

from research.residual_20to20.data import CFG, digest
from research.residual_20to20.run import load_model
from research.structured_residual.core import correction
from research.structured_residual.spectrum import regularizer


def measure(params, gradients):
    return {name: ('unused' if grad is None else float(grad.norm()))
            for (name, _), grad in zip(params, gradients)}


def check(cache):
    torch.set_num_threads(4)
    path = cache / 'fit.pt'
    fit = torch.load(path, map_location='cpu')
    history = fit['history'][:8]
    base = fit['base'][:8]
    target = fit['truth'][:8] - base
    received = {}
    for seed in CFG['seeds']:
        for arm, kind in [('C0', None), ('CS', 'sub'), ('CM', 'mode')]:
            draw = cache / 'archive' / 'trained' / str(seed) / arm
            model, mean, scale = load_model(draw / 'model.pt', 'cpu')
            record = json.loads((draw / 'training.json').read_text())
            params = list(model.named_parameters())
            delta = correction(model, history, history, base, mean, scale)
            supervised = ((delta-target)/scale).square().mean()
            source = tuple(p for _, p in params)
            total = supervised
            metrics = {}
            if kind:
                reg, coverage = regularizer(delta, kind, torch.arange(20))
                total = total + record['lambda'] * reg
                gradient = torch.autograd.grad(reg, source, retain_graph=True, allow_unused=True)
                metrics.update(constraint_value=float(reg.detach()), coverage=float(coverage),
                               constraint_grad_norm_by_parameter=measure(params, gradient))
            grads = torch.autograd.grad(total, source, allow_unused=True)
            if any(g is None or not bool(g.isfinite().all()) for g in grads):
                raise ValueError(f'Nonfinite or disconnected parameter in {seed}/{arm}')
            metrics.update(parameter_count=sum(p.numel() for _, p in params),
                           lambda_archived=record['lambda'], total_grad_norm_by_parameter=measure(params, grads),
                           training_first=record['training'][0], training_last=record['training'][-1])
            received[f'{seed}/{arm}'] = metrics
    return {'fit_sha256': digest(path), 'fit_case_ids': fit['cases'][:8], 'models': received}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('cache', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    args.output.write_text(json.dumps(check(args.cache), indent=2) + '\n')


if __name__ == '__main__':
    main()
