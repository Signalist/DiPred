"""Independently check archived issued bytes, counts, clocks, model pins and aggregate scores."""
import json,sys
from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image
import hashlib
study=Path('research/feedback_identification')
sys.path.insert(0,str(study/'eval_protocol'))
from streams import MANIFEST,truth,sha
def main():
    files={(r['stage'],r['name']):r for r in MANIFEST['files']}
    out=study/'experiments/outer';counter=0;values=0;worst=0
    sources=json.loads((study/'experiments/outer-sources.json').read_text())
    for stage,methods in sources.items():
        for name,src in methods.items():
            p=Path(src);snap=pd.read_csv(p/'receipts.csv.gz')
            result=json.loads((p/'result.json').read_text());lead=np.load(p/'lead.npz')['mse']
            assert set(snap.file)=={n for (s,n) in files if s==stage}
            assert set(snap.seed)=={42,7,109}
            assert sha((p/'models.json').read_bytes())==result['model_sha']
            for (f,seed),g in snap.groupby(['file','seed']):
                rr=files[stage,f]
                archive=np.memmap(p/(str(seed)+'-'+rr['role']+'-'+f+'.f32'),'f4','r').reshape(-1,200,2,2048)
                assert len(archive)==len(g) and list(g.k)==list(range(len(g)))
                for idx,r in g.iterrows():
                    v=archive[r.k]; assert sha(v.tobytes())==r.issued and r.labels_before==r.k*200
                    assert r.offset==r.k*v.nbytes
                    err=v.astype('d')-truth(rr,r.k)
                    measured=(err**2).mean(-1).T
                    worst=max(worst,abs(measured-lead[idx]).max())
                    values+=measured.size;counter+=1
                    np.testing.assert_allclose(measured,lead[idx],rtol=5e-10,atol=1e-16)
    pics=list(out.glob('*.png'))
    for file in pics:
        with Image.open(file) as img:assert img.width*2==img.height*5
    print(json.dumps(dict(issued_fields=counter,channel_leads=values,max_abs_error=worst,
                          figures_at_5_to_2=len(pics)),indent=2))
if __name__=='__main__':main()

