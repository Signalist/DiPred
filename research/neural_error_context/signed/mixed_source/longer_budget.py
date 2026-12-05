"""Source-only bounded optimization check; keep the issued candidate unchanged."""
from io_mixed import HERE, get, device
from fit_mixed import train, todev


if __name__ == '__main__':
    device()
    destination = HERE / 'budget3000'
    destination.mkdir(exist_ok=True)
    data = {}
    for role in ('fit', 'source_selection', 'sim_fit', 'sim_validation'):
        obj = get(role)
        data[role] = (todev(obj), obj['rows'])
    for arm in ('signed', 'xonly', 'generic'):
        train(arm, 42, 'mixed', 3000, data, output_dir=destination)
