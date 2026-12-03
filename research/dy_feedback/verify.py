"""Audit matched training, the held split, graph and physical metric identities."""
import numpy as np
import pandas as pd
import torch

from .common import OUT, SEEDS, RELEASE, SCHEDULE, cache, digest, read_json, setup, source
from .train import ARMS, objective
from ..dy_residual.data import normalized


def verify_graph():
    values,_ = cache('selection')
    model,mu,sd=source(42,'stage-B')
    model.interpolator.requires_grad_(False)
    h,b,r=normalized(tuple(v[:2] for v in values),mu,sd)
    _,ends=objective(model,'A-self',h,b,r)
    _,other=objective(model,'A-self',h,b,-r)
    assert all(torch.equal(a,b) for a,b in zip(ends,other))
    assert torch.autograd.grad(ends[-1].sum(),ends[0],allow_unused=True)[0] is None
    _,ends=objective(model,'B-each',h,b,r)
    ic=model.interpolator.encode(h,b)
    final=(model.interpolator.trajectory(ic,ends[-1])-r).square().mean()
    g=torch.autograd.grad(final,ends)
    assert min(v.norm().item() for v in g)>0
    print('Last-round trajectory loss gradients at each F endpoint:',[v.norm().item() for v in g])


def main():
    setup()
    verify_graph()
    lock=read_json(OUT/'lock.json')
    for seed in SEEDS:
        receipts=[read_json(OUT/'formal'/str(seed)/(a+'.json')) for a in ARMS]
        assert len({r['batch_order_sha256'] for r in receipts})==1
        assert all(r['steps']==600 for r in receipts)
        prior,_,_=source(seed,'stage-B')
        for arm in ARMS:
            new=torch.load(OUT/'formal'/str(seed)/(arm+'.pt'),map_location='cpu')['model']
            assert all(torch.equal(v.cpu(),new['interpolator.'+k])
                       for k,v in prior.interpolator.state_dict().items())
    hashes=[]
    for role in ('fit','selection','assessment'):
        hashes.append({x['sha256_first200'] for x in read_json(RELEASE/f'cache-{role}.json')['cases']})
    for cohort in lock['cohorts'].values():
        hashes.append({x['sha256_first200'] for x in cohort})
    assert len(set.union(*hashes))==sum(map(len,hashes))
    old=np.load(RELEASE/'assessment-scores.npz')
    keys={'Backbone':'Native','C0':'{}/SimpleRes-published/direct',
          'IF-single':'{}/IF-single/single','DY-path-joint':'{}/DY-path-joint/sparse'}
    table=pd.read_csv(OUT/'assessment.csv.gz')
    cases=read_json(OUT/'assessment-cases.json')
    for method,template in keys.items():
        for seed in SEEDS:
            rows=table[(table.method==method)&(table.seed==seed)]
            rows=rows[rows['round']==rows['round'].max()].set_index(['file','start','lead'])
            index=[(case['file'],case['start'],j+1) for case in cases for j in range(20)]
            expected=old[template.format(seed)].mean(axis=2).ravel()
            np.testing.assert_allclose(rows.loc[index,'mse'],expected,rtol=3e-5,atol=1e-10)
    for role in ('selection','assessment','cross_Re','same_Re'):
        tab=pd.read_csv(OUT/(role+'.csv.gz'))
        assert (tab.groupby(['method','seed','file','start','round']).lead.nunique()==20).all()
        assert not tab.duplicated(['method','seed','file','start','round','lead']).any()
        np.testing.assert_allclose(tab.mse-tab.true_energy,tab.energy-tab.alignment,atol=2e-9)
    print('All frozen-I tensors, cohort identities, historical matched scores, and lead decompositions verified.')


if __name__=='__main__':
    main()
