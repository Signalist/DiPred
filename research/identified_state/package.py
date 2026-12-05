"""Package weight files and one complete multi-method issue, plus a content ledger."""
import csv
import hashlib
import io
import sys
import tarfile
from .core import *
from research.window_transfer.verify import fieldhash


def weights(action):
    target=OUT/'models';target.mkdir(exist_ok=True)
    for folder in sorted((OUT/'fits').iterdir()):
        paths=[p.parent/'best.pt' for p in sorted(folder.glob('*/fit.json'))]
        arch=target/(folder.name+'.tar.gz')
        if action=='pack':
            with tarfile.open(arch,'w:gz') as tar:
                for p in paths:
                    data=p.read_bytes();item=tarfile.TarInfo(str(p.relative_to(OUT)));item.size=len(data)
                    tar.addfile(item,io.BytesIO(data))
        with tarfile.open(arch) as tar:
            assert len(tar.getmembers())==len(paths)
            for p in paths:
                data=tar.extractfile(str(p.relative_to(OUT))).read()
                assert hashlib.sha256(data).hexdigest()==w.read_json(p.parent/'fit.json')['sha']
                if action=='restore':
                    tmp=p.with_suffix('.partial');tmp.write_bytes(data);tmp.replace(p)


def example():
    role='confirm';seed=42;k=3;name=w.read_json(OUT/'inputs.json')[role][0]['file']
    dest=OUT/'example';dest.mkdir(exist_ok=True);snap=CACHE/'conditions'/role/name
    with np.load(snap/'3.npz') as f:
        np.savez_compressed(dest/'condition.npz',**{key:f[key] for key in f.files})
    np.savez_compressed(dest/'reveal.npz',Y=np.load(snap/'3-label.npy'))
    hashes={}
    for source,folder,tags in [('scores','issued',['Native','map','grid','adam','head','ordinary','cross','crossDonor','cosa','linear']),
                               ('optimization','optimization',['adamQuad64'])]:
        rows=pd.read_csv(OUT/source/role/str(seed)/(name+'.csv.gz'))
        raw=np.memmap(CACHE/folder/role/str(seed)/(name+'.f32'),mode='r',dtype='f4').reshape(-1,10,2,20,32,64)
        for arm in tags:
            row=rows[(rows.arm==arm)&(rows.k==k)].iloc[0];value=raw[row.offset]
            assert fieldhash(value)==row.issued
            np.savez_compressed(dest/(arm+'.npz'),issued=value);hashes[arm]=row.issued
    w.save_json(dest/'index.json',dict(role=role,file=name,seed=seed,k=k,issued=hashes))


def ledger(action):
    p=OUT/'artifacts.csv'
    rows=[['path','bytes','sha256']]
    for f in sorted(HERE.rglob('*')):
        if f.is_file() and f!=p and f.suffix not in ('.pt','.pyc'):
            rows.append([str(f.relative_to(HERE)),str(f.stat().st_size),w.digest(f)])
    if action=='ledger':
        with p.open('w') as out:csv.writer(out,lineterminator='\n').writerows(rows)
    else:
        with p.open() as src:assert list(csv.reader(src))==rows
    print(len(rows)-1,'artifacts')


if __name__=='__main__':
    op=sys.argv[1]
    if op in ('pack','restore','weights'):weights(op)
    elif op=='example':example()
    elif op in ('ledger','check'):ledger(op)
    else:raise ValueError(op)
