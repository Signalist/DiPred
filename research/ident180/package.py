"""Export private checkpoints locally and index independently verifiable public evidence."""
import csv,hashlib,os,sys,tarfile,tempfile
from .common import *
def hashfile(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for x in iter(lambda:f.read(8*1024*1024),b''):h.update(x)
    return h.hexdigest()
def bundle():
    dest=SOURCE/'.cache/ident180-release';dest.mkdir(exist_ok=True,parents=True)
    weights={str(p.relative_to(ROOT)):hashfile(p) for p in sorted((RESULTS/'weights').rglob('*.pt'))}
    assert weights
    key=digest(HERE/'protocol/seal.json')[:12]
    out=dest/('correctors-'+key+'.tar.gz')
    if not out.exists():
        with tempfile.NamedTemporaryFile(dir=dest,delete=False) as temp:tmp=Path(temp.name)
        try:
            with tarfile.open(tmp,'w:gz',compresslevel=3) as f:
                for n in weights:f.add(ROOT/n,arcname=n,recursive=False)
            try:os.link(tmp,out)
            except FileExistsError:pass
        finally:tmp.unlink()
    with tarfile.open(out) as f:
        assert len(f.getmembers())==len(weights) and {m.name for m in f.getmembers()}==set(weights)
        for m in f:assert m.isfile() and sha(f.extractfile(m).read())==weights[m.name]
    save(RESULTS/'weights.json',weights)
    save(RESULTS/'bundle.json',dict(file=out.name,sha256=hashfile(out),bytes=out.stat().st_size,weights=len(weights),
         parent=load(PARENT/'results/local-bundle.json')))
    print(out)
def issued():
    lock=load(HERE/'protocol/seal.json');out=[]
    for stage in ('outer','numerical'):
        for task in 'AB':
            for n in lock['arms'][task]:
                for seed in SEEDS:
                    f=CACHE/'measured'/stage/task/n/str(seed)/'fields.f32'
                    assert f.stat().st_size==len(rows(stage))*9*2*2*20*32*64*4
                    receipts=pd.read_csv(f.with_name('receipts.csv.gz'),usecols=['offset','b','z'])
                    frame_bytes=2*20*32*64*4;h=hashlib.sha256()
                    assert len(receipts)==len(rows(stage))*9
                    with f.open('rb') as src:
                        for receipt in receipts.itertuples():
                            assert receipt.offset==src.tell()
                            block=memoryview(src.read(2*frame_bytes));assert len(block)==2*frame_bytes
                            assert sha(block[:frame_bytes])==receipt.b and sha(block[frame_bytes:])==receipt.z
                            h.update(block)
                        assert not src.read(1)
                    out.append(dict(panel=stage,task=task,arm=n,seed=seed,cache=str(f.relative_to(CACHE)),
                        bytes=f.stat().st_size,verified_block_pairs=len(receipts),sha256=h.hexdigest()))
    pd.DataFrame(out).to_csv(RESULTS/'issued.csv',index=False)
def index():
    dest=RESULTS/'artifacts.csv'
    with dest.open('w',newline='') as f:
        w=csv.writer(f,lineterminator='\n');w.writerow(['path','bytes','sha256'])
        for p in sorted(HERE.rglob('*')):
            if p.is_file() and p!=dest and p.suffix not in ('.pt','.pyc','.f32') and '__pycache__' not in p.parts:
                w.writerow([str(p.relative_to(HERE)),p.stat().st_size,hashfile(p)])
def verify(git_head=None):
    import subprocess
    manifest=pd.read_csv(RESULTS/'artifacts.csv')
    for r in manifest.itertuples():
        p=HERE/r.path
        assert p.stat().st_size==r.bytes and hashfile(p)==r.sha256,p
        if git_head:
            blob=subprocess.check_output(['git','cat-file','blob',git_head+':'+str(p.relative_to(ROOT))],cwd=ROOT)
            assert sha(blob)==r.sha256,p
    if git_head:
        paths=set(subprocess.check_output(['git','ls-tree','-r','--name-only',git_head,'--',str(HERE.relative_to(ROOT))],cwd=ROOT,text=True).splitlines())
        allnames={str((HERE/r).relative_to(ROOT)) for r in manifest.path}|{str((RESULTS/'artifacts.csv').relative_to(ROOT))}
        assert paths==allnames,(paths-allnames,allnames-paths)
if __name__=='__main__':
    if sys.argv[1]=='verify':verify(sys.argv[2] if len(sys.argv)>2 else None)
    else:{'bundle':bundle,'issued':issued,'index':index}[sys.argv[1]]()
