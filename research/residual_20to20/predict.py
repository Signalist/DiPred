"""Publish exactly 20 forecast frames from exactly 20 observed frames."""

import argparse
from pathlib import Path

import torch

from ..structured_residual.core import Native, correction
from .data import predict_native
from .run import load_model


@torch.no_grad()
def forecast(native, model, initial, mean, scale):
    base = predict_native(native, initial)
    return base + correction(model, initial, initial, base, mean, scale)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('checkpoint', type=Path)
    parser.add_argument('initial', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--device', default='cuda')
    args = parser.parse_args()
    native = Native(args.device)
    initial = torch.load(args.initial, map_location=args.device).float()
    model, mean, scale = load_model(args.checkpoint, args.device)
    torch.save(forecast(native, model, initial, mean, scale).cpu(), args.output)
