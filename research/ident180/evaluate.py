"""Isolated nine-window issue/score loop, with explicit physical and parameter counterfactuals."""
from .models import *
from .native_bank import CheckedNative
from .predict import Predictor
from .estimator import stats

def block_metrics(y,b,z):
    r=y-b;c=z-b;e=y-z
    m=np.stack([a.mean((-1,-2)) for a in (r*r,e*e,2*r*c,c*c)],-1)
    np.testing.assert_allclose(m[...,0]-m[...,1],m[...,2]-m[...,3],rtol=1e-8,atol=1e-15)
    mu=e.mean(1,keepdims=True)
    mean=float(np.mean(mu**2));dyn=float(np.mean((e-mu)**2))
    assert np.isclose(mean+dyn,m[...,1].mean())
    return m,dict(mean_field=mean,dynamic=dyn,increment=float(np.mean(np.diff(e,axis=1)**2)),
                  perimeter_mean=float(np.concatenate([mu[:,:,:,0].ravel(),mu[:,:,:,-1].ravel(),mu[:,:,0,1:-1].ravel(),mu[:,:,-1,1:-1].ravel()]).dot(
                      np.concatenate([mu[:,:,:,0].ravel(),mu[:,:,:,-1].ravel(),mu[:,:,0,1:-1].ravel(),mu[:,:,-1,1:-1].ravel()]))/(2*(2*32+2*62))))

def err(y,z):
    return (y.double()-z.double()).square().mean().item()

def difference(y,old,new):
    c=new.double()-old.double();r=y.double()-old.double()
    dot=(2*r*c).mean().item();power=c.square().mean().item()
    assert np.isclose(err(y,old)-err(y,new),dot-power,rtol=1e-8,atol=1e-15)
    return dot,power

def causal_views(net,h,b,a,st,k,z,prev):
    if isinstance(net,Estimator):
        p,x=net.pending
        return (b+net.correction(p,b,x,net.previous),b+net.correction(p,b,x,net.base),net.theta.clone())
    if isinstance(net,Legacy):
        m=net.reg;actual=m.local
        m.local=prev;last=b+m.delta(h,b,a,st,k)
        m.local=None;offline=b+m.delta(h,b,a,st,k);m.local=actual
        return last,offline,actual.clone() if actual is not None else m.weights.clone()
    return z,z,None

@torch.no_grad()
def run(task,name,seed,stage,actual=False,single=False):
    if stage in ('outer','numerical'):
        seal=load(HERE/'protocol/seal.json');assert name in seal['arms'][task]
    setup(seed);tag=source_hash();table=rows(stage)
    if single:table=[next(v for v in table if v['domain']==d) for d in DOMAINS]
    dest=CACHE/'measured'/stage/task/name/str(seed)
    if single:dest=CACHE/'small'/task/name/str(seed)
    dest.mkdir(exist_ok=True,parents=True)
    ck=checkpoint(task,name,seed)
    token=dict(stage=stage,task=task,arm=name,seed=seed,actual=actual,small=single,
        selection=digest(HERE/'protocol/seal.json') if stage in ('outer','numerical') else None,
        weights=digest(ck) if ck else None,implementation=digest(HERE/'evaluate.py'))
    if (dest/'complete.json').exists():
        done=load(dest/'complete.json');assert done['identity']==token
        for n,v in done['artifacts'].items():assert digest(dest/n)==v
        return done['score']
    if actual:
        api=Predictor(task,seed,name);session=api.session;net=session.model;native=session.native
    else:
        net=build(task,name,seed,ck);native=Native();session=Session(task,native,net,task=='B')
    t0=tick();torch.cuda.reset_peak_memory_stats();traces=[];scores=[];all_m=[];issue=update=0.
    with (dest/'fields.f32').open('wb') as archive:
        for i,r in enumerate(table):
            obs=observe(r);start=r['issue_time']-19*r['dt']
            if actual:
                api.reset(host(obs.h),r['dt'],start)
            else:
                session.native=CheckedNative(task,r,native,tag);session.reset(obs.h,r['dt'],start)
            first=sha(host(session.h).tobytes());expected=first;prev=None
            if hasattr(net,'history'):assert len(net.history)==0 and torch.equal(net.theta,net.base)
            for k in range(9):
                h=session.h;a=session.anchor;st=session.state
                hh=sha(host(h).tobytes());assert hh==expected and session.k==k and session.pending is None
                t=tick()
                if actual:
                    bb,zz=api.predict_block();b=torch.from_numpy(bb).cuda();z=torch.from_numpy(zz).cuda()
                else:
                    b,z=session.predict_block();bb,zz=host(b),host(z)
                issue+=tick()-t
                pos=archive.tell();pair=np.stack([bb[0],zz[0]])
                archive.write(pair.tobytes());archive.flush()
                assert np.isfinite(pair).all()
                row=dict(arm=name,task=task,seed=seed,domain=r['domain'],file=r['file'],start=r['start'],k=k,
                    h=hh,b=sha(bb.tobytes()),z=sha(zz.tobytes()),offset=pos,issue_frame=20+20*k,
                    issue_time=r['issue_time']+20*k*r['dt'],labels_before=20*k if task=='B' else 0)
                if task=='B':
                    last,off,before=causal_views(net,h,b,a,st,k,z,prev)
                    y=obs.label(k);row.update(without_last=err(y,last),without_any=err(y,off))
                    row['latest_dot'],row['latest_power']=difference(y,last,z)
                    row['cumulative_dot'],row['cumulative_power']=difference(y,off,z)
                    expected=sha(host(y).tobytes());t=tick();frame=40+20*k
                    if actual:api.reveal(host(y),last_frame=frame,observed_through=start+(frame-1)*r['dt'])
                    else:session.reveal(y,last_frame=frame,observed_through=start+(frame-1)*r['dt'])
                    update+=tick()-t
                    if isinstance(net,Estimator):
                        if k<8:
                            p,x=net.pending;after=b+net.correction(p,b,x,net.theta)
                            g,q=net.history[-1];eig=torch.linalg.eigvalsh(g.double())
                            reg=torch.linalg.eigvalsh((g+net.prior).double())
                            row.update(condition=float((eig[...,-1]/eig[...,0].clamp_min(1e-12)).median()),
                                reg_condition=float((reg[...,-1]/reg[...,0]).median()),eig_min=float(eig[...,0].min()),
                                eig_max=float(eig[...,-1].max()),effective_rank=float((eig>eig[...,-1:]*1e-5).sum(-1).double().mean()))
                        else:after=z;assert torch.equal(before,net.theta)
                        row.update(step_rms=float((net.theta-before).square().mean().sqrt()),drift_rms=float((net.theta-net.base).square().mean().sqrt()))
                    elif isinstance(net,Legacy):
                        after=b+net.delta(h,b,a,st,k) if k<8 else z
                        w=net.reg.local if net.reg.local is not None else net.reg.weights
                        row.update(step_rms=float((w-before).square().mean().sqrt()),drift_rms=float((w-net.reg.weights).square().mean().sqrt()))
                    else:after=z
                    if k<8:
                        row['support_after']=err(y,after)
                        row['support_dot'],row['support_power']=difference(y,z,after)
                    prev=before
                else:expected=row['b']
                traces.append(row)
            assert session.k==9 and session.pending is None
            for k in range(9):
                rec=traces[-9+k];pair=np.memmap(dest/'fields.f32','f4','r',offset=rec['offset'],shape=(2,2,20,32,64))
                assert sha(pair[0].tobytes())==rec['b'] and sha(pair[1].tobytes())==rec['z']
                if k<8 and task=='A':assert traces[-8+k]['h']==rec['b']
                y=host(obs.label(k))[0].astype('d');m,parts=block_metrics(y,pair[0].astype('d'),pair[1].astype('d'))
                all_m.append(m);scores.append(dict(domain=r['domain'],file=r['file'],start=r['start'],k=k,
                    mse=float(m[...,1].mean()),raw=float(m[...,0].mean()),**parts))
    def by_domain(df):
        return df.groupby(['domain','file','start']).mse.mean().groupby(['domain','file']).mean().groupby('domain').mean().to_dict()
    frame=pd.DataFrame(scores);result=dict(domain=by_domain(frame),tail=by_domain(frame[frame.k==8]))
    pd.DataFrame(traces).to_csv(dest/'receipts.csv.gz',index=False);frame.to_csv(dest/'windows.csv.gz',index=False)
    np.savez_compressed(dest/'metrics.npz',metrics=np.asarray(all_m))
    assert len(all_m)==9*len(table) and np.isfinite(all_m).all()
    save(dest/'cost.json',cost(t0,native.calls,blocks=len(all_m),cached=len(all_m)-native.calls,issue_seconds=issue,reveal_seconds=update))
    save(dest/'complete.json',dict(identity=token,score=result,artifacts={f:digest(dest/f) for f in ['receipts.csv.gz','windows.csv.gz','metrics.npz','cost.json']}))
    return result
