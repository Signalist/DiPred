"""Index the local physical archives and the published protocol180 artifacts."""
import csv
import hashlib
import sys
from pathlib import Path
from ..paths import CACHE, HERE, load
from ..train import SEEDS


def file_hash(path):
    h=hashlib.sha256()
    with path.open('rb') as reader:
        for buf in iter(lambda:reader.read(4*1024*1024), b''):
            h.update(buf)
    return h.hexdigest()


def index():
    receipts=HERE/'results/issued-archives.csv'
    with receipts.open('w',newline='') as out:
        wr=csv.writer(out,lineterminator='\n');wr.writerow(['task','arm','seed','relative_to_cache','bytes','sha256'])
        for task,s in load(HERE/'results/outer-lock.json').items():
            for arm in s['arms']:
                for seed in SEEDS:
                    p=CACHE/'outer'/task/arm/str(seed)/'fields.f32'
                    wr.writerow([task,arm,seed,p.relative_to(CACHE),p.stat().st_size,file_hash(p)])
    summary=HERE/'results/artifacts.csv'
    with summary.open('w',newline='') as out:
        wr=csv.writer(out,lineterminator='\n');wr.writerow(['path','bytes','sha256'])
        for path in sorted(HERE.rglob('*')):
            if path.is_file() and '__pycache__' not in path.parts and path!=summary:
                wr.writerow([path.relative_to(HERE),path.stat().st_size,file_hash(path)])


def check():
    with (HERE/'results/artifacts.csv').open() as src:
        for row in csv.DictReader(src):
            p=HERE/row['path']
            assert p.stat().st_size==int(row['bytes']) and file_hash(p)==row['sha256'],row['path']


if __name__=='__main__':
    check() if sys.argv[1:] == ['check'] else index()
