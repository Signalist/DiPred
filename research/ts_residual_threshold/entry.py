"""Freeze and resume the first eligible issue before its verification labels are read."""
import csv
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from .data import (ARCHIVE, HERE, RESULT, ROLES, SEEDS, Source, configure, digest,
                   fingerprint, groups, load_model, read, save)
from .sampler import Level, now, start


@torch.no_grad()
def compute_entry(model, h, previous, base, files, j, seed, settings):
    tick = now(base.device)
    level, z, fixed, _ = start(model, h, previous, base, files, j, seed,
                               settings['fixed'], settings['low_time'])
    ready = now(base.device)
    past, low = level.read(z)
    return level, z, fixed, past, low, ready - tick, now(base.device) - ready


def first_window_folder(role, seed, group):
    return ARCHIVE / 'first-window' / digest(HERE / 'settings.json') / role / str(seed) / str(group)


def binding(h, previous, base, files, seed):
    return dict(files=files, model_seed=seed, window=2, settings_sha=digest(HERE / 'settings.json'),
                history=[fingerprint(x) for x in h], previous_raw=[fingerprint(x) for x in previous],
                current_raw=[fingerprint(x) for x in base])


def write_entry(folder, entry, identity, original_four):
    level, z, fixed, past, low, prep_seconds, read_seconds = entry
    n = len(identity['files'])
    draws = len(z) // n
    replay = level.base[:n] + fixed.reshape(draws, n, *fixed.shape[1:]).mean(0)
    torch.testing.assert_close(replay, original_four, rtol=1e-6, atol=2e-6)
    payload = dict(z=z.cpu(), fixed=fixed.cpu(), past=past.cpu(), low=low.cpu(),
                   known_s=level.known_s.cpu(), clock=level.clock.cpu(),
                   fields=[x[:n].cpu().clone() for x in level.fields])
    folder.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=folder.parent) as tmp:
        staging = Path(tmp) / 'entry'
        staging.mkdir()
        torch.save(payload, staging / 'entry.pt')
        save(staging / 'receipt.json', dict(identity=identity, draws=draws,
             payload_sha=digest(staging / 'entry.pt'), prep_seconds=prep_seconds,
             read_seconds=read_seconds, original_max_abs=float((replay - original_four).abs().max())))
        os.rename(staging, folder)


def restore_entry(folder, model, h, previous, base, identity):
    receipt = read(folder / 'receipt.json')
    if receipt['identity'] != identity or digest(folder / 'entry.pt') != receipt['payload_sha']:
        raise ValueError(f'First-window identity or payload mismatch in {folder}')
    cache = torch.load(folder / 'entry.pt', map_location=base.device)
    count = receipt['draws']

    def repeat(x):
        return x.repeat(count, 1, 1, 1, 1)

    level = Level(model, tuple(repeat(x) for x in cache['fields']), cache['known_s'],
                  cache['clock'], repeat(h - previous), repeat(base))
    return (level, cache['z'], cache['fixed'], cache['past'], cache['low'],
            receipt['prep_seconds'], receipt['read_seconds'])


def main():
    configure()
    settings = read(HERE / 'settings.json')
    rows = []
    for seed in SEEDS:
        model = load_model(seed)
        for role in ROLES:
            for group, (origin, _, files) in enumerate(groups(role)):
                folder = first_window_folder(role, seed, group)
                with Source(role, seed).open(files) as src:
                    h = src.observed(origin + 20)
                    src.history(h, 1, origin)
                    previous, base = src.issued(0, 'raw'), src.issued(1, 'raw')
                    identity = binding(h, previous, base, files, seed)
                    if not folder.exists():
                        entry = compute_entry(model, h, previous, base, files, 1, seed, settings)
                        write_entry(folder, entry, identity, src.issued(1, 'ts4'))
                    resumed = restore_entry(folder, model, h, previous, base, identity)
                    level, z, _, past, low, _, _ = resumed
                    with torch.no_grad():
                        ph, fut = level.read(z)
                    # Both outputs must survive a fresh forward at the restored state.
                    assert torch.equal(ph, past) and torch.equal(fut, low)
                    receipt = read(folder / 'receipt.json')
                    rows.append(dict(role=role, seed=seed, group=group, files=' '.join(files),
                                     paths=len(z), window=2, history_start=origin+20,
                                     forecast_start=origin+40, payload_sha=receipt['payload_sha'],
                                     receipt_sha=digest(folder / 'receipt.json'),
                                     archived_fixed_four_max_abs=receipt['original_max_abs']))
            print('Archived', role, seed, flush=True)
    path = RESULT / 'first-window-archive.csv'
    with path.open('w', newline='') as out:
        table = csv.DictWriter(out, fieldnames=list(rows[0]), lineterminator='\n')
        table.writeheader()
        table.writerows(rows)


if __name__ == '__main__':
    main()
