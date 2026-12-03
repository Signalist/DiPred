"""Apply a selected corrector to a 20-frame history in physical units."""

import argparse
from pathlib import Path

import torch

from ..residual_20to20.data import predict_native
from ..structured_residual.core import Native
from .data import CFG, digest, read_json
from .train import load_model, residual, schedule_for


@torch.no_grad()
def predict(history, native, corrector, mean, scale, schedule):
    base = predict_native(native, history)
    delta = residual(corrector, (history - mean) / scale, (base - mean) / scale, schedule)
    return base + delta * scale


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path, help='sealed run directory')
    parser.add_argument('method', choices=tuple(CFG['primary_schedules']))
    parser.add_argument('seed', type=int, choices=CFG['seed_order'])
    parser.add_argument('observed', type=Path, help='physical velocity tensor [B,2,20,32,64]')
    parser.add_argument('output', type=Path)
    parser.add_argument('--device', default='cuda')
    args = parser.parse_args()
    chosen = read_json(args.run / 'freeze.json')['selections'][str(args.seed)]['chosen'][args.method]
    weight = args.run / 'formal' / str(args.seed) / f"{chosen['file']}.pt"
    if digest(weight) != chosen['sha256']:
        raise ValueError('Selected corrector checkpoint changed')
    model, mean, scale = load_model(weight, args.method, args.device)
    history = torch.load(args.observed, map_location=args.device)
    native = Native(device=args.device)
    forecast = predict(history, native, model, mean, scale, schedule_for(args.method))
    torch.save(forecast.cpu(), args.output)


if __name__ == '__main__':
    main()
