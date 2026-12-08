"""Keep learned weights in the authorized workspace and verify the public scalar artifacts."""
import csv,hashlib,sys,tarfile
from pathlib import Path
from .common import *

def hashed(p):
    h=hashlib.sha256()
    with p.open('rb') as fd:
        for block in iter(lambda:fd.read(4*1024*1024),b''):h.update(block)
    return h.hexdigest()

def pack():
    manifest=load(RESULTS/'weights.json');dest=SOURCE/'.cache/transfer180-release'
    dest.mkdir(exist_ok=True,parents=True)
    seal=digest(HERE/'protocol/deploy.json')[:12]
    out=dest/('correctors-'+seal+'.tar.gz')
    with tarfile.open(out,'w:gz',compresslevel=3) as bundle:
        for name,value in sorted(manifest.items()):
            path=HERE/name
            assert digest(path)==value
            bundle.add(path,arcname=str(path.relative_to(ROOT)),recursive=False)
    with tarfile.open(out) as bundle:
        for member in bundle:
            name=str(Path(member.name).relative_to(HERE.relative_to(ROOT)))
            assert sha(bundle.extractfile(member).read())==manifest[name]
    save(RESULTS/'local-bundle.json',dict(file=out.name,sha256=hashed(out),bytes=out.stat().st_size,weights=len(manifest)))
    print(out)

def indexes():
    with (RESULTS/'issued-archives.csv').open('w',newline='') as fd:
        out=csv.writer(fd,lineterminator='\n');out.writerow(['task','arm','seed','cache_relative','bytes','sha256'])
        for task,s in load(HERE/'protocol/deploy.json').items():
            for n in s['arms']:
                for seed in SEEDS:
                    directory=CACHE/'outer'/task/n/str(seed)
                    expected={'fields.f32'}
                    if s['arms'][n]['spec']['family']=='separate':expected.add('states.f32')
                    files=sorted(directory.glob('*.f32'))
                    assert {f.name for f in files}==expected
                    for f in files:
                        out.writerow([task,n,seed,str(f.relative_to(CACHE)),f.stat().st_size,hashed(f)])
    index=RESULTS/'artifacts.csv'
    with index.open('w',newline='') as fd:
        out=csv.writer(fd,lineterminator='\n');out.writerow(['path','bytes','sha256'])
        for p in sorted(HERE.rglob('*')):
            if p.is_file() and p!=index and p.suffix not in ('.pt','.pyc') and '__pycache__' not in p.parts:
                out.writerow([str(p.relative_to(HERE)),p.stat().st_size,hashed(p)])

def check():
    for r in csv.DictReader((RESULTS/'artifacts.csv').open()):
        p=HERE/r['path']
        assert p.stat().st_size==int(r['bytes']) and hashed(p)==r['sha256'],r['path']

if __name__=='__main__':
    {'pack':pack,'index':indexes,'check':check}[sys.argv[1]]()
