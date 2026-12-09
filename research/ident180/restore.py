"""Restore the two authorized local checkpoint bundles and verify their complete contents."""
import os,tarfile,tempfile
from pathlib import Path
from .common import ROOT,SOURCE,PARENT,RESULTS,load,sha,digest

def restore():
    old=load(PARENT/'results/local-bundle.json');new=load(RESULTS/'bundle.json')
    bundles=[(SOURCE/'.cache/transfer180-release'/old['file'],old,
              {'research/transfer180/'+k:v for k,v in load(PARENT/'results/weights.json').items()}),
             (SOURCE/'.cache/ident180-release'/new['file'],new,load(RESULTS/'weights.json'))]
    for archive,card,expected in bundles:
        if digest(archive)!=card['sha256']:raise ValueError('local bundle hash mismatch '+str(archive))
        with tarfile.open(archive,'r:gz') as tar:
            members=tar.getmembers()
            if len(members)!=len(expected) or {m.name for m in members}!=set(expected):raise ValueError('unexpected archive members')
            payload={}
            for m in members:
                p=ROOT/m.name
                if not m.isfile() or p.suffix!='.pt' or Path(m.name).is_absolute() or '..' in Path(m.name).parts:raise ValueError(m.name)
                data=tar.extractfile(m).read()
                if sha(data)!=expected[m.name]:raise ValueError(m.name)
                if p.exists():
                    if digest(p)!=expected[m.name]:raise FileExistsError('checkpoint differs '+str(p))
                else:
                    if ROOT not in p.resolve().parents:raise ValueError(str(p))
                    payload[p]=data
            for p,data in payload.items():
                p.parent.mkdir(parents=True,exist_ok=True)
                with tempfile.NamedTemporaryFile(dir=p.parent,delete=False) as temp:
                    temp.write(data);tmp=temp.name
                try:
                    try:os.link(tmp,p)
                    except FileExistsError:pass
                    if digest(p)!=expected[str(p.relative_to(ROOT))]:raise ValueError(str(p))
                finally:os.unlink(tmp)
        print(archive.name,len(expected),'verified;',len(payload),'restored')
if __name__=='__main__':restore()
