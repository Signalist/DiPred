"""Leave-trajectory-fold-out diagnostic for purely historical linear transfer."""
import numpy as np
import torch
from research.corrector_residual_feedback.data import write_tensor
from .common import CACHE, OUT, atomic_json, groups, register, save_csv, sha, study
from .features import apply_matrix, continuation, fit_transfer


def run():
    import time
    tick = time.perf_counter()
    register()
    s = study()
    data = s.get('train')[0]
    assert len(data.cases)==822 and len(groups(data.cases))==46
    rows = []
    tracks = sorted(groups(data.cases))
    for fold in range(4):
        inside = [i for i,c in enumerate(data.cases) if tracks.index(c['file'])%4!=fold]
        outside = sorted(set(range(822))-set(inside))
        k = fit_transfer(data,inside)
        for ids in torch.tensor(outside).split(16):
            x,p,y = (v[ids] for v in (data.x,data.p,data.y))
            h = x-data.previous_p[ids]
            R = y-p
            reset = x[:,:,-1:]-p
            delay = reset+continuation(x)
            kh = apply_matrix(k,h)
            for name,a in [('zero',torch.zeros_like(R)),('same-lead',h),('signed-transfer',kh),
                           ('persistence',reset),('delay',delay)]:
                n = R.double().square().mean((1,2,3,4))
                u = a.double().square().mean((1,2,3,4))
                c = (a.double()*R).mean((1,2,3,4))
                e = (a.double()-R).square().mean((1,2,3,4))
                for i,nv,uv,cv,ev in zip(ids,n.tolist(),u.tolist(),c.tolist(),e.tolist()):
                    case=data.cases[i]
                    rows.append(dict(fold=fold,file=case['file'],start=case['start'],method=name,native=nv,C=cv,U=uv,mse=ev))
    save_csv('linear_oof.csv',rows)
    matrix = fit_transfer(data,list(range(822)))
    atomic_json(OUT/'transfer.json',dict(matrix=matrix.cpu().tolist(),ridge=.01,folds=4,tracks=tracks))
    print('L0', {name:np.mean([v['mse'] for v in rows if v['method']==name]) for name in sorted({v['method'] for v in rows})},flush=True)
    atomic_json(CACHE/'probe_time.json',dict(seconds=time.perf_counter()-tick))

if __name__=='__main__':
    run()
