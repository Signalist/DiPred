"""Publish every fitted checkpoint in bounded, independently verifiable archives."""
import argparse
import hashlib
import io
import json
import tarfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent / 'results'
BUNDLE = ROOT / 'weights'
INDEX = BUNDLE / 'index.json'
LIMIT = 32 * 1024 ** 2


def sha(blob):
    return hashlib.sha256(blob).hexdigest()


def make():
    BUNDLE.mkdir(exist_ok=True)
    models = {}
    content = {}
    for receipt in sorted(ROOT.rglob('fit.json')):
        rec = json.loads(receipt.read_text())
        for key in ('best', 'short'):
            path = receipt.parent / (key + '.pt')
            h = rec[key]
            assert sha(path.read_bytes()) == h
            models[str(path.relative_to(ROOT))] = h
            content[h] = path

    parts = []
    pending = []
    size = 0
    def flush():
        name = 'weights-%02d.tar.gz' % (len(parts) + 1)
        path = BUNDLE / name
        if path.exists():
            with tarfile.open(path, 'r:gz') as old:
                if old.getnames() == pending:
                    parts.append({'name': name, 'sha256': sha(path.read_bytes())})
                    return
        with tarfile.open(path, 'w:gz', compresslevel=3) as archive:
            for h in pending:
                blob = content[h].read_bytes()
                entry = tarfile.TarInfo(h)
                entry.size = len(blob)
                archive.addfile(entry, io.BytesIO(blob))
        parts.append({'name': name, 'sha256': sha(path.read_bytes())})

    for h, path in content.items():
        n = path.stat().st_size
        if size + n > LIMIT and pending:
            flush()
            pending = []
            size = 0
        pending.append(h)
        size += n
    if pending:
        flush()
    INDEX.write_text(json.dumps({'parts': parts, 'models': models}, indent=2) + '\n')


def unpack(write):
    reg = json.loads(INDEX.read_text())
    targets = {}
    for rel, h in reg['models'].items():
        p = (ROOT / rel).resolve()
        if ROOT not in p.parents:
            raise ValueError(rel)
        targets.setdefault(h, []).append(p)
    for part in reg['parts']:
        path = BUNDLE / part['name']
        assert sha(path.read_bytes()) == part['sha256']
        with tarfile.open(path, 'r:gz') as archive:
            for entry in archive:
                blob = archive.extractfile(entry).read()
                assert sha(blob) == entry.name
                for p in targets.pop(entry.name):
                    if write:
                        p.parent.mkdir(exist_ok=True, parents=True)
                        if not p.exists() or sha(p.read_bytes()) != entry.name:
                            tmp = p.with_suffix('.partial')
                            tmp.write_bytes(blob)
                            tmp.replace(p)
    assert not targets
    print(len(reg['models']), 'verified checkpoint paths in', len(reg['parts']), 'archives')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('mode', nargs='?', choices=['create','restore','verify'], default='create')
    mode = parser.parse_args().mode
    if mode == 'create':
        make()
    unpack(mode == 'restore')
