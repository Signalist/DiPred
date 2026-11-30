"""Download the single external PIV file as opaque bytes and verify the publisher checksum."""
import concurrent.futures
import hashlib
import os
import time
from pathlib import Path
import requests

URL = 'https://zenodo.org/records/20765567/files/cylinder_vel.mat'
MD5 = '4cc876439c48f7970afa477ea17d217a'
SIZE = 1082404799
BLOCK = 8 * 1024 ** 2
CACHE = Path(os.environ.get('LONG_PIV_CACHE', Path(__file__).resolve().parents[1] / '.cache/long-piv'))


def checksum(path, algorithm):
    h = hashlib.new(algorithm)
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(2**20), b''):
            h.update(block)
    return h.hexdigest()


def fetch(start):
    end = min(start + BLOCK, SIZE) - 1
    path = CACHE / f'part-{start}'
    if path.exists() and path.stat().st_size == end-start+1:
        return path
    for attempt in range(12):
        try:
            params = {'download': '1'}
            with requests.Session() as session:
                session.trust_env = (attempt % 4 == 3)
                r = session.get(URL, params=params, headers={'Range': f'bytes={start}-{end}'}, timeout=(12,50))
            r.raise_for_status()
            assert r.headers.get('Content-Range') == f'bytes {start}-{end}/{SIZE}'
            assert len(r.content) == end-start+1
            tmp = path.with_suffix('.tmp')
            tmp.write_bytes(r.content)
            tmp.replace(path)
            return path
        except Exception:
            if attempt == 11:
                raise
            time.sleep(min(2**attempt, 35))


def main():
    CACHE.mkdir(parents=True, exist_ok=True)
    out = CACHE / 'cylinder_vel.mat'
    if out.exists() and checksum(out, 'md5') == MD5:
        return
    with concurrent.futures.ThreadPoolExecutor(max_workers=5) as pool:
        with out.with_suffix('.partial').open('wb') as stream:
            for i, part in enumerate(pool.map(fetch, range(0, SIZE, BLOCK))):
                stream.write(part.read_bytes())
                if i % 16 == 0:
                    print(f'{i+1} blocks assembled', flush=True)
    tmp = out.with_suffix('.partial')
    assert checksum(tmp, 'md5') == MD5
    tmp.replace(out)
    print('Publisher MD5 verified', flush=True)


if __name__ == '__main__':
    main()
