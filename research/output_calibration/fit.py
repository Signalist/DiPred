"""Choose priors only on blocked development streams and differentiable support/query episodes."""
import hashlib,time
from .design import *
from .estimate import precision,solve,config,loss
GRID=(.001,.1,1.,10.,100.)
TRAIN=('fit','expanded')
VALID=('selection','confirm')


def read(roles):
    rows=[];data=[]
    for r in roles:
        p=OUT/'stats';rows.append(pd.read_csv(p/(r+'.csv.gz')))
        with np.load(p/(r+'.npz')) as f:data.append({k:f[k] for k in f.files})
    m=pd.concat(rows,ignore_index=True);a={k:np.concatenate([d[k] for d in data]) for k in data[0]}
    idx=np.flatnonzero(m.k>0)
    assert np.array_equal(m.file.values[idx],m.file.values[idx-1]) and np.array_equal(m.k.values[idx]-1,m.k.values[idx-1])
    return m,a


def risks(m,a,ms,tag):
    tab=m.assign(method=ms,reference=a['mse_map']).groupby(['cohort','file'])[['method','reference']].mean()
    dom=tab.groupby('cohort').mean()
    return dict(tag=tag,score=float((dom.method/dom.reference).mean()),domains=(100*(1-dom.method/dom.reference)).to_dict())


def states(m,a,diag,kind='separate',ret=(0,0)):
    g=a['G'].copy();h=a['h'].copy();v=np.array([ret[0]]*7+[ret[1]])
    if any(ret):
        for k in range(1,int(m.k.max())+1):
            ix=np.flatnonzero(m.k==k);g[ix]=v*g[ix-1]+(1-v)*g[ix];h[ix]=v*h[ix-1]+(1-v)*h[ix]
    after=solve(g,h,diag,kind);z=np.zeros_like(after);idx=np.flatnonzero(m.k>0);z[idx]=after[idx-1]
    return z


def predict(m,a,z):return loss(a['G'],a['h'],a['e2'],z)


def train(seed,tr,va,dest=None):
    def select(pair):
        m,a=pair;mask=m.seed.eq(seed);return m[mask].reset_index(drop=True),{k:v[mask] for k,v in a.items()}
    m,a=select(tr);v,b=select(va);idx=np.flatnonzero(m.k>0)
    # Exact equal-domain/equal-file adjacent-pair loss, normalized by a fixed domain map risk.
    counts=m.iloc[idx].groupby(['cohort','file']).k.transform('size').values
    nf=m.iloc[idx].groupby('cohort').file.transform('nunique').values
    scales=m.assign(mse=a['mse_map']).groupby(['cohort','file']).mse.mean().groupby('cohort').mean()
    wt=torch.tensor(1/(counts*nf*m.cohort.iloc[idx].map(scales).values*m.cohort.nunique()),dtype=torch.float64)
    g,h,e=[torch.from_numpy(a[k]) for k in ('G','h','e2')]
    param=torch.nn.Parameter(torch.full((2,8),np.log(.1),dtype=torch.float64))
    opt=torch.optim.Adam([param],lr=.075);curve=[];best=np.inf;tic=time.perf_counter()
    for epoch in range(101):
        trainloss=None
        if epoch:
            prec=param.exp();ch=torch.linalg.cholesky(g[idx-1]+torch.diag_embed(prec)/8)
            z=torch.cholesky_solve(h[idx-1,...,None],ch)[...,0]
            err=e[idx]-2*(z*h[idx]).sum(-1)+(z*(g[idx]@z[...,None])[...,0]).sum(-1)
            obj=(wt*err.mean(1)*SCALE**2).sum()
            opt.zero_grad();obj.backward();gn=float(param.grad.norm());opt.step();trainloss=float(obj.detach())
        d=param.detach().exp().numpy().copy();zv=states(v,b,d);score=risks(v,b,predict(v,b,zv),'prior')
        curve.append(dict(epoch=epoch,train=trainloss,score=score['score'],domains=score['domains'],precision=d.tolist()))
        if score['score']<best:best=score['score'];chosen=d.copy();pick=epoch
    rec=dict(seed=seed,files=m.file.nunique(),pairs=len(idx),epochs=100,backwards=100,
             episode_exposures=100*len(idx),order=hashlib.sha256(m.iloc[idx][['file','k']].to_csv(index=False).encode()).hexdigest(),
             gradient_last=gn,selected=pick,seconds=time.perf_counter()-tic,curve=curve)
    folder=OUT if dest is None else dest
    folder.mkdir(parents=True,exist_ok=True)
    w.save_json(folder/('prior-'+str(seed)+'.json'),rec);return chosen.tolist()


def fold_report(m,a,tests):
    # Four interleaved Re-ranked folds inside each validation cohort. Select on other files, score untouched fold.
    md=m[['cohort','file']].drop_duplicates().copy()
    def reval(name):return float(name.split('-')[-1].split('_')[0].split('.')[0])
    md['re']=md.file.map(reval);md=md.sort_values(['cohort','re','file']);md['fold']=md.groupby('cohort').cumcount()%4
    mapping=md.set_index(['cohort','file']).fold.to_dict()
    folds=np.array([mapping[k] for k in zip(m.cohort,m.file)]);cv=[]
    for fold in range(4):
        for arm in ('separate',):
            cand={k:v for k,v in tests.items() if k[0]==arm};ii=folds!=fold
            sub=lambda mask,ms:risks(m[mask],{'mse_map':a['mse_map'][mask]},ms[mask],arm)
            win=min(cand,key=lambda k:sub(ii,cand[k])['score']);rr=sub(~ii,cand[win])
            cv.append(dict(fold=fold,lm=win[1],lv=win[2],files=m[~ii].file.nunique(),**rr))
    md.to_csv(OUT/'fold-files.csv',index=False);w.save_json(OUT/'folds.json',cv)


def main():
    tr=read(TRAIN);va=read(VALID);m,a=va
    rows=[];tests={};selected={};lock=dict(register=w.digest(OUT/'register.json'),protocol=w.digest(HERE/'protocol.json'),
              parent=w.digest(old.OUT/'freeze.json'),fixed={},learned={})
    for arm in ('mean','gain','separate'):
        best=np.inf
        for lm in GRID if arm!='gain' else (.1,):
            for lv in GRID if arm!='mean' else (.1,):
                z=states(m,a,precision(lm,lv),arm);ms=predict(m,a,z);rr=risks(m,a,ms,arm)
                rows.append(dict(arm=arm,lm=lm,lv=lv,**rr));tests[arm,lm,lv]=ms
                if rr['score']<best:best=rr['score'];lock['fixed'][arm]=[lm,lv];selected[arm]=ms
    lm,lv=lock['fixed']['separate'];lock['fixed']['recursive']=[lm,lv];best=np.inf
    for rm in (0,.75):
        for rv in (0,.75):
            z=states(m,a,precision(lm,lv),ret=(rm,rv));ms=predict(m,a,z);rr=risks(m,a,ms,'recursive')
            rows.append(dict(arm='recursive',lm=lm,lv=lv,rm=rm,rv=rv,**rr))
            if rr['score']<best:best=rr['score'];lock['retention']=[rm,rv];selected['recursive']=ms
    lock['learned']={str(s):train(s,tr,va) for s in SEEDS}
    d=np.array([lock['learned'][str(s)] for s in m.seed])
    selected['prior']=predict(m,a,states(m,a,d));selected.update({n:a['mse_'+n] for n in ('map','linear','cosa','cross')})
    scores={n:risks(m,a,ms,n) for n,ms in selected.items()}
    lock['fair_ref']=min(('map','linear','cosa','cross'),key=lambda n:scores[n]['score'])
    lock['Flin']=min((n for n in selected if n!='cross'),key=lambda n:scores[n]['score'])
    lock['candidate']=min(('mean','gain','separate','recursive','prior'),key=lambda n:scores[n]['score'])
    lock['scores']=scores
    fold_report(m,a,tests)
    # Entire-condition leave-one-domain-out selection exposes ranking reversals.
    by=[]
    for dom in m.cohort.unique():
        ii=(m.cohort!=dom).to_numpy()
        for group,candidates in [('prior-grid',{str(k):v for k,v in tests.items() if k[0]=='separate'}),('methods',selected)]:
            pick=min(candidates,key=lambda k:risks(m[ii],{'mse_map':a['mse_map'][ii]},candidates[k][ii],k)['score'])
            by.append(dict(held=dom,kind=group,chosen=pick,**risks(m[~ii],{'mse_map':a['mse_map'][~ii]},candidates[pick][~ii],pick)))
    w.save_json(OUT/'held-domains.json',by);w.save_json(OUT/'grid.json',rows);w.save_json(OUT/'linear-freeze.json',lock)
    print('frozen linear',lock['fair_ref'],lock['Flin'],lock['candidate'],lock['fixed'],lock['retention'],flush=True)


if __name__=='__main__':
    import sys
    if sys.argv[1:]==['folds']:
        m,a=read(VALID)
        tests={('separate',lm,lv):predict(m,a,states(m,a,precision(lm,lv))) for lm in GRID for lv in GRID}
        fold_report(m,a,tests)
    else:main()
