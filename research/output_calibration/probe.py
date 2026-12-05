"""Freeze one projected response probe using development support/query results."""
import sys
from .fit import *


def original_states(m,arm):
    parts=[]
    for (role,s,name),q in m.groupby(['role','seed','file'],sort=False):
        rows,_=fields(role,name,s);rows=rows[rows.arm==arm].set_index('k');prior=np.zeros((2,8))
        net=models(s) if arm=='cosa' else None
        for idx,row in q.iterrows():
            if arm=='cosa':
                meta,raw=fields(role,name,s);v=meta[(meta.k==row.k)&(meta.arm=='map')].iloc[0]
                args=issue_args(snap(role,name,row.k));gate=Design(args,gpu(raw[v.offset])[None],net,False).gate.cpu().numpy()
            else:gate=1.
            parts.append((idx,(prior*gate)@TRANS.T));prior=np.fromstring(rows.loc[row.k,'z_after'],sep=' ').reshape(2,8)
    return np.stack([z for _,z in sorted(parts,key=lambda v:v[0])])


def base_states(m,a,lock):
    name=lock['Flin']
    if name in ('linear','cosa'):return original_states(m,name)
    if name=='map':return np.zeros_like(a['h'])
    d=np.array([config(name,lock,s)[0] for s in m.seed]);_,ret,kind=config(name,lock,42)
    return states(m,a,d,kind,ret)


def pinv(g,h):
    val,u=np.linalg.eigh(g);keep=val>val[...,-1:]*1e-12
    tmp=(u.swapaxes(-1,-2)@h[...,None])[...,0]
    return (u@(np.where(keep,tmp/np.maximum(val,1e-30),0)[...,None]))[...,0]


def evaluate(roles,lock):
    m,a=read(roles);z=base_states(m,a,lock);base=predict(m,a,z)
    if lock['Flin'] in BASE:base=a['mse_'+lock['Flin']]
    oracle=predict(m,a,pinv(a['G'],a['h']));res=[];selected={}
    for mode in MODES:
        g=a['DG'+mode];h=a['Dh'+mode]-np.einsum('ncri,nci->nr',a['DX'+mode],z)
        chol=np.linalg.cholesky(g+np.eye(4)*.1/4)
        after=np.linalg.solve(chol.transpose(0,2,1),np.linalg.solve(chol,h[...,None]))[...,0]
        use=np.zeros_like(after);ix=np.flatnonzero(m.k>0);use[ix]=after[ix-1]
        ideal=pinv(g,h)
        def err(state):return base+SCALE**2*(-2*(state*h).sum(1)+np.einsum('ni,nij,nj->n',state,g,state))
        pred=err(use)
        result=m.copy();result['mode']=mode;result['Flin']=base;result['map']=a['mse_map'];result['oracle_linear']=oracle
        result['issued_risk']=pred;result['support_fit']=err(after);result['oracle_direction']=err(ideal)
        result['state_norm']=np.linalg.norm(use,axis=1);result['next_state']=[' '.join(map(str,x)) for x in after]
        result['max_gain_overlap']=np.abs(a['DX'+mode][:,:,:,7]).max(axis=(1,2));res.append(result)
        selected[mode]=pred
    return pd.concat(res,ignore_index=True),m,base,selected


def run():
    lock=w.read_json(OUT/'linear-freeze.json');allrows=[]
    for roles in (TRAIN,VALID):
        res,m,base,sc=evaluate(roles,lock);allrows.append(res)
    val=risks(m,{'mse_map':base},sc['project'],'project')
    sg={str(s):1-risks(m[m.seed==s],{'mse_map':base[m.seed==s]},sc['project'][m.seed==s],'project')['score'] for s in SEEDS}
    promote=val['score']<=.99 and min(val['domains'].values())>0 and min(sg.values())>0
    pd.concat(allrows).to_csv(OUT/'probe-development.csv.gz',index=False)
    lock.update(probe=bool(promote),probe_validation=val,probe_seed_fraction=sg,linear_receipt=w.digest(OUT/'linear-freeze.json'))
    w.save_json(OUT/'freeze.json',lock);print('frozen',lock['Flin'],val,sg,'promote',promote,flush=True)


if __name__=='__main__':
    if len(sys.argv)==1:run()
    else:
        lock=w.read_json(OUT/'freeze.json');r,m,b,s=evaluate(sys.argv[1:],lock)
        r.to_csv(OUT/'probe-posthoc.csv.gz',index=False)
