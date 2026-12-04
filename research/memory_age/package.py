"""Portable verified weights and a code/results ledger; full field sinks stay in local cache."""
import csv,hashlib,io,sys,tarfile
from .common import HERE,OUT,ARMS,parent

def weights(action):
    lock=parent.read_json(OUT/'freeze.json')
    for arm in ARMS:
        p=OUT/'models'/(arm+'.tar.gz');p.parent.mkdir(exist_ok=True)
        names=[f'fits/{arm}/{s}/best.pt' for s in parent.SEEDS]
        if action=='pack':
            with tarfile.open(p,'w:gz',compresslevel=3) as t:
                for n in names:
                    data=(OUT/n).read_bytes()
                    f=tarfile.TarInfo(n);f.size=len(data);t.addfile(f,io.BytesIO(data))
        with tarfile.open(p) as t:
            for n in names:
                data=t.extractfile(n).read()
                assert hashlib.sha256(data).hexdigest()==lock['weights'][n]
                if action=='restore':
                    path=OUT/n;path.parent.mkdir(parents=True,exist_ok=True)
                    tmp=path.with_suffix('.partial');tmp.write_bytes(data);tmp.replace(path)


def ledger(action):
    p=OUT/'artifacts.csv'
    rows=[['path','bytes','sha256']]
    for item in sorted(HERE.rglob('*')):
        if item.is_file() and item!=p and item.suffix not in ('.pyc','.pt'):
            rows.append([str(item.relative_to(HERE)),str(item.stat().st_size),parent.digest(item)])
    if action=='ledger':
        with p.open('w') as f:csv.writer(f,lineterminator='\n').writerows(rows)
    else:
        with p.open() as f:assert list(csv.reader(f))==rows
    print(len(rows)-1,'artifacts',flush=True)


if __name__=='__main__':
    action=sys.argv[1]
    if action in ('pack','restore','weights'):weights(action)
    elif action in ('ledger','check'):ledger(action)
    else:raise ValueError(action)
