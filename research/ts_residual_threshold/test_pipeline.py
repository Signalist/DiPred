"""Exercise publication and scoring with synthetic fields and the real frozen network."""
import numpy as np
import pytest
import torch

from research.residual_mechanism.common import base_model
from .data import HERE, OUT, configure, load_model, read
from .entry import binding, compute_entry, write_entry
from .experiment import SLOTS, checked, issues, score


@pytest.mark.skipif(not torch.cuda.is_available() or not (OUT / 'ts-42.pt').is_file(),
                    reason='Requires CUDA and the frozen TS checkpoint')
def test_archive_precedes_scoring(tmp_path):
    configure()
    generator = torch.Generator(device='cuda').manual_seed(2026)
    history, previous, base = [
        torch.randn((1, 2, 20, 32, 64), generator=generator, device='cuda') * .01
        for _ in range(3)
    ]
    inputs = [x.clone() for x in (history, previous, base)]
    model = load_model(42)
    simple = base_model(42)
    simple[0].eval().requires_grad_(False)
    settings = dict(read(HERE / 'settings.json'), max_updates=1)
    names = ['fixture']
    entry = compute_entry(model, history, previous, base, names, 1, 42, settings)
    entry_folder = tmp_path / 'first-window'
    write_entry(entry_folder, entry, binding(history, previous, base, names, 42),
                base + entry[2].mean(0, keepdim=True))
    for expected, epsilon in [('reached', 1.), ('update_budget', 0.)]:
        folder = tmp_path / expected
        issues(folder, model, simple, history, previous, base, names, 1, 42, settings, epsilon)
        resumed = tmp_path / (expected + '-resumed')
        issues(resumed, model, simple, history, previous, base, names, 1, 42, settings, epsilon, entry_folder)
        receipt = checked(folder, epsilon)
        cached_receipt = checked(resumed, epsilon)
        for key in ('archive_sha', 'ensembles_sha', 'simple_sha'):
            assert receipt[key] == cached_receipt[key]
        for direct, cached in zip(receipt['rows'], cached_receipt['rows']):
            for key in ('initial_history_mse', 'stop_history_mse', 'updates', 'trials', 'status'):
                assert direct[key] == cached[key]
        assert len(receipt['rows']) == 4
        assert all(r['status'] == expected for r in receipt['rows'])
        fields = np.load(folder / 'fields.npy', mmap_mode='r')
        if expected == 'reached':
            assert all(r['updates'] == 0 for r in receipt['rows'])
            np.testing.assert_array_equal(fields[SLOTS.index('low_forecast')],
                                          fields[SLOTS.index('threshold_forecast')])
        else:
            assert all(r['updates'] == 1 and r['stop_history_mse'] < r['initial_history_mse']
                       for r in receipt['rows'])
        # Construct synthetic verification labels only after the issue has been sealed.
        truth = torch.zeros_like(base)
        draws, windows = score(folder, receipt, truth, base, base, 0, 'fixture')
        assert len(draws) == 4 and len(windows) == 1
        assert windows[0]['all_four'] == (expected == 'reached')
        for index, row in enumerate(draws):
            u, v = np.mean(np.square(fields[SLOTS.index('threshold_forecast'), index].astype('d')),
                           axis=(1, 2, 3))
            assert (row['threshold_u'], row['threshold_v']) == (u, v)
    assert all(torch.equal(x, y) for x, y in zip(inputs, (history, previous, base)))
    assert all(not p.requires_grad and p.grad is None for p in model.parameters())
