"""Compare each loss on identical held-out states from its seed's unconstrained policy."""
import argparse
import pandas as pd
import torch
from flow import Native, fields
from .common import Background, OUT, batches, issue, load_head
from .patches import K, diagnostics, overlap, patches, spectral


def top_space(correction):
    values, vectors = spectral(patches(correction))
    return vectors[..., -K:], diagnostics(values, K)[0]


@torch.no_grad()
def measure(seed):
    native, bg = Native(), Background()
    heads = {arm: load_head(arm, seed) for arm in 'ABCDE'}
    results = []
    for rows, initial in batches('development', [400, 40], 200):
        memory = bg.memory(initial)
        path = list(issue(native, bg, initial, memory, 200, heads['A']))
        truth = fields(rows, 20, 200)
        for t, history, backbone, base_c, _ in path:
            target, valid = top_space(truth[:, :, t:t+20] - backbone)
            for arm, model in heads.items():
                c = model(initial, history, backbone, t, memory, base_c)
                pred, ok = top_space(c)
                valid_adj = ok[:, 1:] & ok[:, :-1]
                valid_target = ok & valid
                def masked_mean(value, mask):
                    return (value * mask).sum(1) / mask.sum(1).clamp_min(1)
                adjacent = masked_mean(overlap(pred[:, 1:], pred[:, :-1]), valid_adj)
                alignment = masked_mean(overlap(pred, target), valid_target)
                for j, row in enumerate(rows):
                    results.append(dict(file=row['file'], group=row['group'], start=row['start'],
                                        first=t+1, arm=arm, seed=seed, pred_adj=adjacent[j].item(),
                                        target_overlap=alignment[j].item(), valid=valid_target[j].float().mean().item(),
                                        valid_adj=valid_adj[j].float().mean().item()))
    pd.DataFrame(results).to_csv(OUT / f'predicted_subspaces_{seed}.csv', index=False)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--seeds', type=int, nargs='+', default=[42, 109])
    for seed in parser.parse_args().seeds:
        measure(seed)
