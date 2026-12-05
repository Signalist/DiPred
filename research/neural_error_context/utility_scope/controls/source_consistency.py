"""Compare recomputed absolute errors to previously published source validation receipts."""
import json
import pandas as pd
from seven_bank import HERE,V5,ROLES,CACHE
from state_data import file_hash
def verify():
    out=[]
    names={'A':'neural/mixed/signed/42','X':'neural/mixed/xonly/42','T':'anchor/multi/x_only/42','G':'neural/mixed/generic/42','S':'spectral_history','Q':'BIV'}
    for role in ROLES:
        a=json.loads((HERE/f'{role}_identity.json').read_text())
        assert file_hash(CACHE/a['cache'])==a['sha256']
    for role in ROLES[2:]:
        ours=pd.read_csv(HERE/f'{role}_absolute.csv')
        theirs=pd.read_csv(V5/f'{role}_absolute.csv')
        theirs=theirs[theirs.scope=='unique']
        for k,v in names.items():
            merged=ours[ours.method==k].merge(theirs[theirs.arm==v],on='domain',suffixes=('_new','_archived'))
            for a in merged.itertuples():
                out.append(dict(role=role,domain=a.domain,method=k,archived_name=v,new=a.mse_new,archived=a.mse_archived,absolute_error=abs(a.mse_new-a.mse_archived)))
        for k,path in {'X':V5/'signed/mixed_source/mixed_xonly_42_1500_source.csv','G':V5/'signed/mixed_source/mixed_generic_42_1500_source.csv','B':V5/'band_signed_42_source.csv'}.items():
            prior=pd.read_csv(path);prior=prior[prior.role==role].groupby(['domain','file']).mse.mean().groupby('domain').mean()
            for rec in ours[ours.method==k].itertuples():
                archived=prior.loc[rec.domain];out.append(dict(role=role,domain=rec.domain,method=k,archived_name=path.name,new=rec.mse,archived=archived,absolute_error=abs(rec.mse-archived)))
    result=pd.DataFrame(out);assert len(result)>=30
    result.to_csv(HERE/'source_recomputation.csv',index=False)
    assert result.absolute_error.max()<1e-8
if __name__=='__main__':verify()
