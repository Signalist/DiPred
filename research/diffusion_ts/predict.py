"""Predict from one 20-frame observed block using the frozen validation choice."""

import argparse
import json
from pathlib import Path

import torch

from ..structured_residual.core import Native
from .data import digest
from .run import load_joint, paths, predict, variant_options


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('lock', type=Path, help='Validation JSON and adjacent checkpoint')
    parser.add_argument('input', type=Path, help='Physical float tensor [B,2,20,32,64]')
    parser.add_argument('output', type=Path)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--draws', type=int, choices=(1, 4), default=4)
    parser.add_argument('--noise-seed', type=int, default=218243)
    args = parser.parse_args()
    lock = json.loads(args.lock.read_text())
    path = args.lock.parent / lock['path']
    if digest(path) != lock['model_sha256']:
        raise ValueError('Checkpoint does not match the validation record')
    observed = torch.load(args.input, map_location=args.device).float()
    if observed.ndim != 5 or observed.shape[1:] != (2, 20, 32, 64) or not torch.isfinite(observed).all():
        raise ValueError('Expected finite physical velocities in shape [B,2,20,32,64]')
    base = Native(args.device)(observed)
    model, saved = load_joint(path, args.device)
    noise = paths(observed, args.noise_seed)[:args.draws]
    _, band = variant_options(saved['variant'])
    forecasts, histories = predict(model, saved, observed, base, noise,
                                   lock['selected']['steps'], lock['selected']['gain'], band)
    forecast = forecasts.mean(0)
    torch.save({'forecast': forecast.cpu(), 'base': base.cpu(),
                'correction': (forecast - base).cpu(), 'forecasts': forecasts.cpu(),
                'history_estimate': histories.mean(0).cpu()}, args.output)


if __name__ == '__main__':
    main()
