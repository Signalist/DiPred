"""Train a matched-capacity window-mean and learned base-amplitude control."""

import argparse
import json
import os
import time
from pathlib import Path

import torch
from torch import nn

from ..core import CONFIG, WINDOW, Context, Native, sha
from ..data import load_cases, normalization, policy_cache
from ..evaluate import evaluate, quick_score, shared_cases, shared_score, timing
from ..run import candidate_path, read_model, save_json
from ..train import fit_stage, optimizer


class AmplitudeControl(nn.Module):
    """Learn the mean correction and a pointwise, lead-shared gain on base fluctuations."""

    def __init__(self):
        super().__init__()
        self.context = Context()
        self.head = nn.Sequential(
            nn.Conv2d(32, 27, 3, padding=2, dilation=2), nn.SiLU(), nn.Conv2d(27, 4, 1),
        )
        nn.init.normal_(self.head[-1].weight, std=0.02)
        nn.init.zeros_(self.head[-1].bias)

    def forward(self, initial, history, base):
        batch, _, _, ny, nx = base.shape
        context = self.context(torch.cat([
            x.reshape(batch, -1, ny, nx) for x in (initial, history, base)
        ], dim=1))
        mean, gain = self.head(context).unsqueeze(2).chunk(2, dim=1)
        return mean + gain * (base - base.mean(dim=2, keepdim=True))


def run(args):
    root = args.run
    provenance = json.loads((root / 'provenance.json').read_text())
    if provenance['smoke']:
        raise ValueError('Use the registered full run for study-control training')
    native = Native()
    train, tr_receipts = load_cases(args.data, 'train', 'cuda')
    dev, dev_receipts = load_cases(args.data, 'development', 'cuda')
    mean, scale = normalization(train)
    if (tr_receipts, dev_receipts) != (provenance['train'], provenance['development']):
        raise ValueError('Input data differs from main run')
    out = root / 'amplitude_control'
    out.mkdir(exist_ok=True)
    save_json(out / 'provenance.json', {
        'main_run_sha256': sha(root / 'provenance.json'),
        'implementation_sha256': sha(Path(__file__)),
        'arm': 'CA', 'initialization': 'paired context initialization, distinct 4-output head',
        'trigger': 'R0 development-tuning MSE advantage concentrated in window means',
    })
    warm_cache = None
    for seed in CONFIG['seeds']:
        path = candidate_path(out, 'CA', seed, 0.)
        path.mkdir(parents=True, exist_ok=True)
        receipt_path = path / 'training.json'
        if receipt_path.exists() and (path / 'common_history.npz').exists():
            if sha(path / 'model.pt') != json.loads(receipt_path.read_text())['weight_sha256']:
                raise ValueError(f'Weight checksum mismatch in {path}')
            continue
        torch.manual_seed(seed)
        model = AmplitudeControl().cuda()
        opt = optimizer(model)
        if warm_cache is None:
            warm_cache = policy_cache(native, None, train, 1, mean, scale)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        started = time.monotonic()
        warm = fit_stage(model, opt, warm_cache, mean, scale, seed, CONFIG['warmup_steps'])
        warm['seconds'] = time.monotonic() - started
        warm['peak_cuda_bytes'] = torch.cuda.max_memory_allocated()
        warm_path = path / 'warmup.pt'
        torch.save({'model': model.state_dict(), 'optimizer': opt.state_dict(), 'log': warm}, warm_path)
        torch.cuda.reset_peak_memory_stats()
        started = time.monotonic()
        stages = []
        for i, (depth, steps) in enumerate(CONFIG['stages'], 1):
            tick = time.monotonic()
            before = native.calls
            model.eval()
            cache = policy_cache(native, model, train, depth, mean, scale)
            torch.cuda.synchronize()
            stage = {'depth': depth, 'steps': steps, 'cache_rows': len(cache[1]), 'native_calls': native.calls - before,
                     'cache_seconds': time.monotonic() - tick, 'calibration': None}
            tick = time.monotonic()
            stage['training'] = fit_stage(model, opt, cache, mean, scale, seed + 1001*i, steps)
            stage['optimization_seconds'] = time.monotonic() - tick
            del cache
            stage['development_mse200'] = quick_score(native, model, dev, mean, scale)
            stages.append(stage)
            print(f'CA seed {seed}, stage {i}: {stage["development_mse200"]:.8g}', flush=True)
        weight_path = path / 'model.pt'
        torch.save({'family': 'amplitude', 'model': model.state_dict(), 'mean': mean.cpu(), 'scale': scale.cpu()}, weight_path)
        record = {
            'arm': 'CA', 'seed': seed, 'requested_gradient_ratio': 0, 'lambda': 0, 'warmup': warm,
            'parameters': sum(p.numel() for p in model.parameters()), 'stages': stages,
            'warmup_sha256': sha(warm_path), 'peak_cuda_bytes': torch.cuda.max_memory_allocated(),
            'seconds': time.monotonic() - started, 'weight_sha256': sha(weight_path),
        }
        evaluate(native, model, dev, mean, scale, path)
        record['timing'] = timing(native, model, dev[0][1][None, :, :WINDOW], mean, scale)
        anchor = read_model(candidate_path(root / 'formal', 'C0', seed, 0.), 'cuda')
        shared = shared_cases(native, anchor, dev, mean, scale)
        shared_score(model, shared, dev, mean, scale, path)
        del shared
        save_json(receipt_path, record)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path)
    parser.add_argument('--data', default=os.environ.get('DIPRED_DATA_ROOT'),
                        required='DIPRED_DATA_ROOT' not in os.environ, type=Path)
    run(parser.parse_args())


if __name__ == '__main__':
    main()
