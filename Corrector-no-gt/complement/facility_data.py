"""Fetch the five registered Dataverse archives by ranges and verify publisher checksums."""
import argparse
import hashlib
import os
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests

CASES = {
    '0463': (718723, 'a6d409edab91be6f2a4ea280596d9e86'),
    '0556': (718726, '663229582c4132b5cec874f68b1cb479'),
    '0679': (718725, 'b18dfd02609e659b2591160b1eecfe9f'),
    '0803': (718724, '96823ddbf8a9b4524a9f353278a55aa0'),
    '1359': (718727, '8eca16624895b6ceb3caae6a006f723b'),
}
SIZE = 1003412536
CHUNK = 16 * 1024 * 1024


def digest(path):
    h = hashlib.md5()
    with path.open('rb') as f:
        for data in iter(lambda: f.read(4 * 1024 * 1024), b''):
            h.update(data)
    return h.hexdigest()


def fetch(folder, workers):
    folder.mkdir(parents=True, exist_ok=True)
    jobs = []
    selected = []
    for case, (file_id, checksum) in CASES.items():
        target = folder / (case + '.npz')
        if target.exists() and digest(target) == checksum:
            continue
        selected.append(case)
        parts = folder / (case + '.parts')
        parts.mkdir(exist_ok=True)
        for offset in range(0, SIZE, CHUNK):
            end = min(SIZE, offset + CHUNK) - 1
            part = parts / str(offset)
            if not part.exists() or part.stat().st_size != end - offset + 1:
                jobs.append((file_id, offset, end, part))

    def get(job):
        file_id, offset, end, part = job
        url = f'https://entrepot.recherche.data.gouv.fr/api/access/datafile/{file_id}'
        for attempt in range(4):
            try:
                with requests.get(url, params={'range_start': offset}, headers={'Range': f'bytes={offset}-{end}'},
                                  timeout=(20, 75), stream=True) as r:
                    expected = f'bytes {offset}-{end}/{SIZE}'
                    if r.status_code != 206 or r.headers.get('Content-Range') != expected:
                        raise IOError((r.status_code, r.headers.get('Content-Range'), expected))
                    tmp = part.with_suffix('.tmp')
                    with tmp.open('wb') as f:
                        for chunk in r.iter_content(1024 * 1024):
                            f.write(chunk)
                    if tmp.stat().st_size != end-offset+1:
                        raise IOError('partial response')
                    os.replace(tmp, part)
                    return
            except (requests.RequestException, OSError) as e:
                print('retry', file_id, offset, attempt+1, str(e)[:160], flush=True)
                if attempt == 3:
                    raise
                time.sleep(1+attempt)

    with ThreadPoolExecutor(workers) as pool:
        for i, _ in enumerate(pool.map(get, jobs), start=1):
            if i == 1 or i % 10 == 0:
                print('verified ranges', i, '/', len(jobs), flush=True)
    for case in selected:
        parts = folder / (case + '.parts')
        tmp = folder / (case + '.npz.tmp')
        with tmp.open('wb') as f:
            for offset in range(0, SIZE, CHUNK):
                f.write((parts / str(offset)).read_bytes())
        if digest(tmp) != CASES[case][1]:
            raise ValueError(f'publisher checksum mismatch for {case}')
        os.replace(tmp, folder / (case + '.npz'))
        print('verified archive', case, flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('folder', type=Path)
    p.add_argument('--workers', type=int, default=8)
    args = p.parse_args()
    fetch(args.folder, args.workers)
