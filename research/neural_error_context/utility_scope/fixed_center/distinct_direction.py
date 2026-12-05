"""Separate the measured opportunity of the native-dependent change from transfer of its coefficient."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
HERE=Path(__file__).resolve().parent

def quantities(d):
    g=d[[f'g{j}{k}' for j in range(5) for k in range(5)]].to_numpy().reshape(-1,5,5)
    a=d[[f'd{j}' for j in range(5)]].to_numpy()
    delta=g[:,:4,4]
    beta=(np.linalg.pinv(g[:,:4,:4],rcond=1e-5,hermitian=True)@delta[:,:,None])[:,:,0]
    energy=g[:,4,4]-2*(beta*delta).sum(1)+np.einsum('ni,nij,nj->n',beta,g[:,:4,:4],beta)
    if np.any(energy < -1.e-8):raise ValueError('invalid projected energy')
    align=a[:,4]-(beta*a[:,:4]).sum(1)
    return np.maximum(energy,0),align

def main():
    d=pd.concat([pd.read_csv(HERE/f'shift{suffix}_moments.csv.gz') for suffix in ('','_external')],ignore_index=True)
    train=d.role.isin(['fit','sim_fit']);g,a=quantities(d)
    tr=d[train];filecount=tr.groupby('domain').file.transform('nunique')
    n=tr.groupby(['domain','file']).origin.transform('size')
    err=tr.groupby(['domain','file']).base.mean().groupby('domain').mean()
    w=(1/(n*filecount*tr.domain.map(err))).to_numpy()
    w/=w.sum();x=d[['c0','c1','c2']].to_numpy();mu=w@x[train];sd=(w@(x[train]-mu)**2).clip(1e-6)**.5
    phi=np.column_stack([np.ones(len(d)),((x-mu)/sd).clip(-4,4)])
    A=phi[train].T@((w*g[train])[:,None]*phi[train]);rhs=phi[train].T@(w*a[train])
    coef=np.linalg.solve(A+.03*np.trace(A)/4*np.eye(4),rhs)
    # Both the source-trained coefficient and the truth-only bound use the same interval.
    wgt=np.clip(phi@coef,-1,1)
    oracle=np.clip(a/np.maximum(g,1e-20),-1,1)
    out=d[['role','domain','file','origin','rate','base']].copy()
    out['orthogonal_energy']=g;out['true_alignment']=a;out['legal_coefficient']=wgt;out['oracle_coefficient']=oracle
    out['legal_gain']=2*wgt*a-wgt**2*g;out['oracle_gain']=2*oracle*a-oracle**2*g
    assert (out.oracle_gain+1e-10>=out.legal_gain).all()
    out.to_csv(HERE/'distinct_windows.csv.gz',index=False)
    cols=['base','orthogonal_energy','true_alignment','legal_gain','oracle_gain']
    tab=out.groupby(['role','domain','file'])[cols].mean().groupby(['role','domain']).mean()
    for k in ('legal_gain','oracle_gain'):tab[k+'_pct_of_fforma6']=100*tab[k]/tab.base
    tab.to_csv(HERE/'distinct_domains.csv')
    (HERE/'distinct_source_model.json').write_text(json.dumps(dict(coef=coef.tolist(),mean=mu.tolist(),sd=sd.tolist(),relative_eigenvalue_cutoff=1e-5,coefficient_domain=[-1,1],fit_sources=['fit','sim_fit']),indent=2)+'\n')
if __name__=='__main__':main()
