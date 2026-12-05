"""Issue established baselines on roles lacking original archived forecasts."""
import sys
from .data import *
from research.identified_state.score import families,delta_field,state_hash
from research.identified_state.model import OutputLinear,identify


@torch.no_grad()
def run(role):
    assert role not in OLD
    (h,b,y),ids,_,clock=stream(role)
    for seed in SEEDS:
        nets,cfg=families(seed);nets['linear']=OutputLinear(False).to(w.DEVICE)
        c0=w.old_model('direct0',seed);base_map=fc.chosen('map',seed);always=fc.restored('always',seed)
        for name in dict.fromkeys(x[0] for x in ids):
            history=History();rows=[];m,p=paths(role,name,seed)
            if m.exists() and p.exists():continue
            m.parent.mkdir(parents=True,exist_ok=True);p.parent.mkdir(parents=True,exist_ok=True)
            states={a:torch.zeros(1,nets[a].rank,device=w.DEVICE) for a in ('linear','cosa','cross')}
            with p.with_suffix('.partial').open('wb') as sink:
                for k,i in enumerate(i for i,v in enumerate(ids) if v[0]==name):
                    args=history.begin(h[i:i+1],b[i:i+1],float(clock[i]));q=snap(role,name,k);q.parent.mkdir(parents=True,exist_ok=True)
                    if not q.exists():np.savez(q,**{key:v.cpu().numpy() for key,v in zip(('H','B','old_B','old_R','valid','clock'),args)})
                    c=b[i:i+1]+w.old_delta(c0,*args[:2]);ref=c+predict_increment(base_map,*args)
                    x,t=feature(args,ref);ff=w.flat(ref).transpose(1,2).flatten(2)
                    factors={a:nets[a](x,t,ff) for a in states}
                    preds=dict(Native=b[i:i+1],C0=c,always=c+predict_increment(always,*args),map=ref,
                               hold=w.blocked(h[i:i+1,:,-1:].expand(-1,-1,200,-1,-1)))
                    for a in states:preds[a]=ref+delta_field(factors[a].apply(states[a]))
                    ids_by_hash={};snapshot=w.digest(q)
                    for a in BASE:
                        z=preds[a][0].cpu().contiguous();sha=w.array_hash(z)
                        if sha not in ids_by_hash:
                            ids_by_hash[sha]=sink.tell()//(z.numel()*4);sink.write(z.numpy().tobytes())
                        rows.append(dict(file=name,seed=seed,cohort=metric_group(role,ids[i][1]),arm=a,k=k,issue=float(clock[i]),labels_before=k*200,
                                         snapshot=snapshot,issued=sha,offset=ids_by_hash[sha],state_before=state_hash(states[a]) if a in states else '-'))
                    sink.flush()
                    truth=y[i:i+1];yp=q.with_name(str(k)+'-label.npy')
                    if not yp.exists():np.save(yp,truth.cpu().numpy())
                    err=w.flat(truth-ref).transpose(1,2).flatten(2)/SCALE
                    for a in states:
                        f=factors[a];states[a]=identify(f.gram(),f.rhs(err),cfg['ridge'][a]).float()
                        rows[-len(BASE)+BASE.index(a)]['z_after']=' '.join(format(v,'.17g') for v in states[a][0].tolist())
                    history.reveal(truth)
            publish_field(p.with_suffix('.partial'),p);pd.DataFrame(rows).to_csv(m,index=False)
        print('base',role,seed,len(ids),flush=True)


if __name__=='__main__':
    w.setup()
    for r in sys.argv[1:]:run(r)
