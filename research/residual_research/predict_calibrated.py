"""Publish a calibrated physical 20-frame prediction using observations only."""
import argparse
import json
from pathlib import Path

import torch

from research.residual_20to20.data import digest, predict_native
from research.residual_20to20.run import load_model
from research.structured_residual.core import Native, correction


@torch.no_grad()
def predict(native, model, initial, mean, scale, weights):
    base = predict_native(native, initial)
    alpha = torch.as_tensor(weights, device=base.device, dtype=base.dtype)
    if alpha.numel() not in (1, base.shape[2]) or not ((0. <= alpha) & (alpha <= 1.)).all():
        raise ValueError('Expected one valid amplitude coefficient or one for each lead')
    delta = correction(model, initial, initial, base, mean, scale) * alpha.view(1, 1, -1, 1, 1)
    return {'base': base, 'correction': delta, 'forecast': base + delta}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('observed', type=Path, help='Physical tensor [B,2,20,32,64]')
    parser.add_argument('checkpoint', type=Path)
    parser.add_argument('calibration', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--seed', default='42', choices=('7','42','109'))
    parser.add_argument('--mode', default='lead', choices=('constant','lead'))
    parser.add_argument('--device', default='cuda')
    args = parser.parse_args()
    record = json.loads(args.calibration.read_text())
    if digest(args.checkpoint) != record['weights_sha256'][args.seed]:
        raise ValueError('Checkpoint does not match the selected calibration seed')
    native = Native(args.device)
    model, mean, scale = load_model(args.checkpoint, args.device)
    initial = torch.load(args.observed, map_location=args.device).float()
    result = predict(native, model, initial, mean, scale, record['coefficients'][args.seed][args.mode])
    torch.save({name: value.cpu() for name, value in result.items()}, args.output)


if __name__ == '__main__':
    main()
