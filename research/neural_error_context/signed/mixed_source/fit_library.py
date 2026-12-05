"""Matched real/simulation fits for two ten-reference controls."""
from io_mixed import get, device
from fit_mixed import train, todev
from wide_library import TenField

if __name__ == '__main__':
    device()
    loaded = {}
    for role in ('fit', 'sim_fit', 'source_selection', 'sim_validation'):
        data = get(role)
        loaded[role] = (todev(data), data['rows'])
    for arm in ('tenblend', 'tenfield'):
        train(arm, 42, 'mixed', 1500, loaded, TenField, 'wide_library.py')
