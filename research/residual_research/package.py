"""Package frozen ablation weights, model traces, and a publication manifest."""
import argparse
import gzip
import json
import tarfile
from pathlib import Path

from research.residual_20to20.data import CFG, digest
from .ablation import ARMS


def pack(run, out):
    frozen = json.loads((run / 'freeze.json').read_text())
    members = ['protocol.json', 'freeze.json']
    expected = {f'{seed}-{arm}' for seed in CFG['seeds'] for arm in ARMS}
    if set(frozen['weights']) != expected:
        raise ValueError('Missing frozen experiment arms')
    for name, sha in frozen['weights'].items():
        receipts = json.loads((run / f'{name}.json').read_text())
        warm_name = f'warm-{name.split("-", 1)[0]}.pt'
        if digest(run / f'{name}.pt') != sha or receipts['weight_sha256'] != sha:
            raise ValueError(f'Checkpoint identity differs: {name}')
        if digest(run / warm_name) != receipts['warm_sha256']:
            raise ValueError(f'Warmup identity differs: {name}')
        members += [f'{name}.pt', f'{name}.json', warm_name]
    archive = out / 'ablation_models.tar.gz'
    ledger = {}
    with archive.open('wb') as stream, gzip.GzipFile(filename='', fileobj=stream, mode='wb', mtime=0) as gz:
        with tarfile.open(fileobj=gz, mode='w') as tar:
            for member in sorted(set(members)):
                path = run / member
                ledger[member] = digest(path)
                info = tarfile.TarInfo(member)
                info.size = path.stat().st_size
                info.mode = 0o644
                with path.open('rb') as payload:
                    tar.addfile(info, payload)
    record = {'archive_sha256': digest(archive), 'checkpoints': len(expected), 'members': ledger}
    (out / 'ablation_models_manifest.json').write_text(json.dumps(record, indent=2) + '\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('fit_run', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    pack(args.fit_run, args.output)


if __name__ == '__main__':
    main()
