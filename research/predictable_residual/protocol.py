"""Select on the registered five trajectories and lock the historical replay inputs."""
import argparse
import json
from pathlib import Path

import pandas as pd
import torch

from research.residual_20to20.data import digest
from research.structured_residual.core import configure
from .probes import GATES, gate_apply, old_models, original
from .train import ARMS, BASELINE_ARMS, SEEDS, corpus, performance, reopen

HERE = Path(__file__).parent
PRIOR = Path('reports/residual_research/statistics')
CALIBRATION = PRIOR/'shrinkage_freeze.json'


def methods(cache, run, arms, device):
    previous = old_models(cache, device)
    calibrated = json.loads(CALIBRATION.read_text())['coefficients']
    probes = json.loads((run/'probes.json').read_text())
    all_methods = {}
    for seed in SEEDS:
        simple = original(previous[seed])
        alpha = calibrated[str(seed)]['constant']
        all_methods[seed] = {
            'M0': lambda h, b: torch.zeros_like(b),
            'M1': simple,
            'M2': lambda h, b, c0=simple, a=alpha: a*c0(h,b)
        }
        for gate in GATES:
            def apply(h, b, gate=gate, c0=simple, key=str(seed)):
                return gate_apply(gate, probes['gates'][key][gate], h, b, c0(h,b), probes['spacing'])
            all_methods[seed]['gate_'+gate] = apply
        for arm in arms:
            model = reopen(run/'models'/f'{arm}-{seed}.pt', device)
            all_methods[seed][arm] = model
    return all_methods


def checksums(cache, run):
    inputs = {
        'probes.json': run/'probes.json',
        'corpus.json': run/'corpus'/'corpus.json',
        'shrinkage_freeze.json': CALIBRATION,
        'full_test_coverage.json': PRIOR/'full_test_coverage.json',
        **{f'code/{p.name}': p for p in (HERE / file for file in ('corpus.py', 'evaluate.py', 'oracles.py',
                                'physics.py', 'probes.py', 'protocol.py', 'train.py'))},
        **{f'old/{seed}': cache/'archive'/'trained'/str(seed)/'C0'/'model.pt' for seed in SEEDS},
        **{f'models/{arm}-{seed}{suffix}': run/'models'/f'{arm}-{seed}{suffix}'
           for arm in ARMS for seed in SEEDS for suffix in ('.json', '.pt')},
    }
    return {key: digest(path) for key, path in inputs.items()}


@torch.no_grad()
def freeze(cache, run):
    configure()
    valid, tracks, is_original, _ = corpus(run/'corpus', 'selection', 'cuda')
    choices = methods(cache, run, ARMS, 'cuda')
    rows = []
    for seed, candidates in choices.items():
        for arm, candidate in candidates.items():
            for cohort, ids in [('expanded', torch.ones_like(is_original)), ('published', is_original)]:
                results = performance(candidate, tuple(x[ids] for x in valid), tracks[ids])
                rows.append({'arm': arm, 'seed': seed, 'cohort': cohort, **results})
    df = pd.DataFrame(rows)
    df.to_csv(run/'selection_all.csv', index=False)
    ranks = df.query("cohort == 'expanded'").groupby('arm').mse.mean()
    strongest = min(BASELINE_ARMS, key=ranks.get)
    candidates = ['gate_'+gate for gate in GATES] + ['transport', 'phase', 'amplitude']
    best = min(candidates, key=ranks.get)
    lock = {'metrics': ['physical_mse', 'relative_l2', '2A', 'Q', 'rho'],
            'selection': 'minimum equal-trajectory physical MSE over three seeds on expanded selection',
            'seeds': SEEDS, 'M3': strongest, 'M4': 'matched', 'M5': best,
            'historical_extra_arms': candidates,
            'selection_sha256': digest(run/'selection_all.csv'),
            'checksums': checksums(cache, run)}
    target = run/'freeze.json'
    rendered = json.dumps(lock, sort_keys=True, indent=2) + '\n'
    if target.exists() and target.read_text() != rendered:
        raise ValueError('Frozen comparison already exists')
    target.write_text(rendered)
    print(ranks.sort_values().to_string(), flush=True)
    print({key: lock[key] for key in ('M3', 'M4', 'M5')}, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('cache', type=Path)
    parser.add_argument('run', type=Path)
    args = parser.parse_args()
    freeze(args.cache, args.run)


if __name__ == '__main__':
    main()
