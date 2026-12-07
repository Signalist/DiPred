"""Seven previously used cylinder trajectories, treated as a separate transfer panel at physical dt .02."""
import numpy as np
import torch
from .register import HERE,ROOT,RESULT,read,save,sha

def register():
    src=ROOT/'research/autoresearch_error_context/frozen_eval/splits.json'
    rows=[dict(r,start=r['origins'][0]) for r in read(src)['fresh'] if r['rate']==1]
    assert len(rows)==len({r['file'] for r in rows})==7
    assert all(r['dt']==.02 and (r['start']+200)*r['stride']<=r['dims'][0] for r in rows)
    save(HERE/'transfer-lock.json',dict(source=sha(src.read_bytes()),cases=rows,
        status='Repeated historical short-window panel. Held out of current fits and selection. Upstream full-system exposure unknown. Original early origin only; same cadence as foil.'))

def dataset():
    from external_data import read_window
    if not (HERE/'candidate-lock.json').exists():raise RuntimeError('Await candidate lock')
    values,rows=[],[]
    for r in read(HERE/'transfer-lock.json')['cases']:
        starts=r['start']+np.arange(5)*40
        chunks,t=read_window(r,starts.tolist())
        assert np.allclose(np.diff(t),.8,atol=.0001,rtol=0)
        uv=torch.cat(list(chunks),1)
        assert uv.shape==(2,200,32,64) and torch.isfinite(uv).all()
        rows.append(dict(r,re=float(r['group']),aoa=None,window_sha=sha(uv.numpy().tobytes())))
        values.append(uv)
    digests=[r['window_sha'] for r in rows]
    foil={r['window_sha'] for rs in read(HERE/'source-lock.json')['cases'].values() for r in rs}
    assert len(set(digests))==7 and not foil.intersection(digests)
    save(RESULT/'cylinder-identities.json',rows)
    return torch.stack(values),rows

if __name__=='__main__':register()
