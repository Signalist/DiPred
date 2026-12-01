"""Fetch the five registered Dataverse archives by ranges and verify publisher checksums."""
import argparse
import hashlib
import os
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from threading import local
from pathlib import Path

import requests

CASES = {
    '0463': (718723, 'a6d409edab91be6f2a4ea280596d9e86'),
    '0556': (718726, '663229582c4132b5cec874f68b1cb479'),
    '0679': (718725, 'b18dfd02609e659b2591160b1eecfe9f'),
    '0803': (718724, '96823ddbf8a9b4524a9f353278a55aa0'),
    '1359': (718727, '8eca16624895b6ceb3caae6a006f723b'),
}
SIZES = {case: (1003412544 if case == '1359' else 1003412536) for case in CASES}
CHUNK = 16 * 1024 * 1024


def digest(path):
    h = hashlib.md5()
    with path.open('rb') as f:
        for data in iter(lambda: f.read(4 * 1024 * 1024), b''):
            h.update(data)
    return h.hexdigest()


def fetch(folder, workers):
    folder.mkdir(parents=True, exist_ok=True)
    selected = []
    urls = {}
    local_state = local()

    def session():
        if not hasattr(local_state, 'http'):
            local_state.http = requests.Session()
        return local_state.http

    def locate(case):
        file_id = CASES[case][0]
        endpoint = f'https://entrepot.recherche.data.gouv.fr/api/access/datafile/{file_id}'
        for attempt in range(8):
            try:
                with session().get(endpoint, allow_redirects=False, stream=True, timeout=(25, 40)) as r:
                    if r.is_redirect:
                        return r.headers['Location']
                    r.raise_for_status()
                    return endpoint
            except requests.RequestException:
                if attempt == 7:
                    raise
                time.sleep(2)

    for case, (_, checksum) in CASES.items():
        target = folder / (case + '.npz')
        if target.exists() and digest(target) == checksum:
            continue
        selected.append(case)
        (folder / (case + '.parts')).mkdir(exist_ok=True)
    with ThreadPoolExecutor(max(1, len(selected))) as pool:
        urls.update(zip(selected, pool.map(locate, selected)))

    def materialize_part(case, start):
        end = min(SIZES[case], start + CHUNK) - 1
        size = end - start + 1
        part = folder / (case + '.parts') / str(start)
        if part.is_file() and part.stat().st_size == size:
            return
        tmp = part.with_suffix('.tmp')
        # A prior interrupted full download may cover the start of this range.
        stream = folder / (case + '.stream')
        available = min(size, max(0, stream.stat().st_size-start)) if stream.is_file() else 0
        if available > (tmp.stat().st_size if tmp.exists() else 0):
            with stream.open('rb') as source:
                source.seek(start)
                tmp.write_bytes(source.read(available))
        for attempt in range(35):
            written = tmp.stat().st_size if tmp.exists() else 0
            if written == size:
                os.replace(tmp, part)
                return
            if written > size:
                raise ValueError(f'invalid cached length in {tmp}')
            first = start + written
            try:
                if attempt and attempt % 5 == 0:
                    urls[case] = locate(case)
                with session().get(urls[case], headers={'Range': f'bytes={first}-{end}'},
                                   timeout=(30, 80), stream=True) as r:
                    expected = f'bytes {first}-{end}/{SIZES[case]}'
                    if r.status_code != 206 or r.headers.get('Content-Range') != expected:
                        raise IOError((r.status_code, r.headers.get('Content-Range'), expected))
                    with tmp.open('ab') as f:
                        for chunk in r.iter_content(256 * 1024):
                            f.write(chunk)
                    if tmp.stat().st_size == size:
                        os.replace(tmp, part)
                        return
                    raise IOError('partial response')
            except (requests.RequestException, OSError) as e:
                # Signed download URLs are transient and should stay out of logs.
                print('retry', case, first, attempt+1, type(e).__name__, flush=True)
                if attempt == 34:
                    raise RuntimeError(f'could not fetch {case} bytes {first}-{end}') from None
                time.sleep(min(2+attempt, 8))

    jobs = [(case, offset) for offset in range(0, max(SIZES.values()), CHUNK)
            for case in selected if offset < SIZES[case]]
    with ThreadPoolExecutor(workers) as pool:
        futures = [pool.submit(materialize_part, *job) for job in jobs]
        for i, future in enumerate(as_completed(futures), start=1):
            future.result()
            if i == 1 or i % 10 == 0:
                print('verified ranges', i, '/', len(jobs), flush=True)
    for case in selected:
        parts = folder / (case + '.parts')
        tmp = folder / (case + '.npz.tmp')
        with tmp.open('wb') as f:
            for offset in range(0, SIZES[case], CHUNK):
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
