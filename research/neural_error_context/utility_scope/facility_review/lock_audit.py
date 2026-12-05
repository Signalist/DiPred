"""Recompute the two committed protocol bindings without initializing any model or reading velocity caches."""
import hashlib
import json
import subprocess
from pathlib import Path
import pandas as pd

HERE=Path(__file__).resolve().parent
SCOPE=HERE.parent;REV=SCOPE/'reverse_observer';FAC=SCOPE/'cohorts/ntnu'
ROOT=Path(subprocess.check_output(['git','-C',str(HERE),'rev-parse','--show-toplevel'],text=True).strip())
COMMIT='f1611c24'
def digest(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for chunk in iter(lambda:f.read(1<<20),b''):h.update(chunk)
    return h.hexdigest()

def run():
    manifest=REV/'prospective_lock.json'
    def pinned(p):
        content=subprocess.check_output(['git','-C',str(ROOT),'show',f'{COMMIT}:{p.relative_to(ROOT)}'])
        assert hashlib.sha256(content).hexdigest()==digest(p)
    pinned(manifest);pack=json.loads(manifest.read_text());rows=[]
    assert len(pack['files'])==509
    for name,expected in pack['files'].items():
        p=ROOT/name;observed=digest(p);assert observed==expected,(name,expected,observed)
        rows.append(dict(classification='predictor',name=name,expected=expected,actual=observed))
    bindings={}
    for role in ('ntnu','meshgraphnets'):
        path=FAC/(role+'_binding.json');pinned(path);b=json.loads(path.read_text())
        assert b['model_sha256']==digest(manifest) and ROOT/b['model']==manifest
        for name,expected in b['protocol_files'].items():
            p=FAC/name;check=digest(p);assert check==expected;rows.append(dict(classification=role,name=name,expected=expected,actual=check))
        bindings[role]=digest(path)
    curves=[]
    for path in sorted(REV.glob('*_curve.csv')):
        if str(path.relative_to(ROOT)) not in pack['files']:continue
        t=pd.read_csv(path);col='update' if 'update' in t else 'step';name=path.name.removesuffix('_curve.csv') if hasattr(path.name,'removesuffix') else path.name[:-10]
        last=name.split('_')[-1]
        if not last.isdigit():continue
        assert t[col].astype(int).tolist()==list(range(int(last)+1))
        sc='validation' if 'validation' in t else 'criterion'
        curves.append(dict(name=name,steps=int(last),selected=int(t.loc[t[sc].idxmin(),col]),score=float(t[sc].min())))
    pd.DataFrame(rows).to_csv(HERE/'verified_hashes.csv',index=False)
    pd.DataFrame(curves).to_csv(HERE/'frozen_training.csv',index=False)
    res=dict(committed_at=COMMIT,model_lock=digest(manifest),forward_identities=len(pack['files']),protocol_identities=len(rows)-len(pack['files']),
             bindings=bindings,primary=pack['original_primary'],spatial_primary=pack['spatial_primary'],spatial_control=pack['primary_spatial_control'])
    (HERE/'verified_binding.json').write_text(json.dumps(res,indent=2)+'\n');print(res)
if __name__=='__main__':run()
