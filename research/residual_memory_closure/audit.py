"""Recheck physical score identities, publication ownership, gradients and independent replay."""
import argparse
import math
import numpy as np
import torch
from research.observable_dynamics.score import measures,FRAMES,WINDOWS
from research.temporal_residual.data import panel,OUT as SOURCES
from research.temporal_residual.evaluation import fingerprint,origins,load_block
from research.residual_autoresearch.audit import denied
from .common import OUT,MODELS,SRC,SEEDS,job,write,read,sha,objective,ck_name
from .deploy import Predictor
from .model import Closure
from .lock import verify
from .score import archive


def arrays(roles):
    errors=dict(mean=0.,frequency=0.,phase=0.);chains=measured=files=0;inputs={}
    for path in sorted((OUT/"legal").glob("*.npz")):
        role,task,name,mode=path.stem.split("_")
        if role not in roles:continue
        meta=read(SOURCES/f"source-{role}.json")["cases"] if task=="short" else origins(role)
        n=1 if task=="short" else 9
        with np.load(path) as z:
            assert list(zip(z["files"],z["starts"]))==[(i["file"],i["start"]) for i in meta]
            assert z["weight_sha"].item()==sha(MODELS/(name+".pt")) and z["sources"].item()==sha(SRC)
            assert list(z["frame_keys"])==FRAMES and list(z["window_keys"])==WINDOWS
            f,w=z["frame"].astype(float),z["window"].astype(float)
            assert f.shape==(len(meta),n,2,20,len(FRAMES)) and w.shape==(len(meta),n,2,len(WINDOWS))
            assert np.isfinite(f).all() and np.isfinite(w).all()
            a=f.mean(3)
            for key,left,right in (("mean",a[...,0],a[...,1]+w[...,0]),("frequency",a[...,1],w[...,1]+w[...,2]),("phase",f[...,1],f[...,5]+f[...,6])):
                np.testing.assert_allclose(left,right,rtol=3e-6,atol=3e-11)
                errors[key]=max(errors[key],float(np.max(abs(left-right))))
            assert int(z["calls"])==(0 if task=="short" else n*math.ceil(len(meta)/8))
            for ix,stream in enumerate(z["receipts"].reshape(-1,n,4)):
                for j,r in enumerate(stream):
                    assert int(r[0])==ix*8 and int(r[1])==j
                    if task=="lttta":
                        k=(role,ix,j)
                        if k not in inputs:inputs[k]=fingerprint(load_block(meta[ix*8:ix*8+8],j))
                        assert inputs[k]==r[2];measured+=1
                if task=="unobserved":
                    assert (stream[:-1,3]==stream[1:,2]).all();chains+=n-1
            files+=1
    return dict(archives=files,feedback_matches=chains,measured_history_matches=measured,max_abs_errors=errors)


@torch.inference_mode()
def release_and_replay(phase):
    ids=origins("calibration")[:8];h=load_block(ids,0);y=load_block(ids,1)
    name=ck_name("lttta","CARRY",337,32)
    net=Predictor("lttta",name,337);net.reset(h)
    denied(lambda:net.score_and_reveal(y))
    p=net.issue();saved=p.clone();p.zero_();denied(net.issue)
    t=y.clone();f,w=net.score_and_reveal(t);t.zero_()
    a,b=measures(saved,y)
    assert np.array_equal(f,a) and np.array_equal(w,b) and torch.equal(net.h,y)
    denied(lambda:net.score_and_reveal(y));net.reset(h);assert torch.equal(net.issue(),saved)
    assert not any(v.requires_grad for v in list(net.native.parameters())+list(net.head.parameters()))
    results=[];calls=net.native.calls
    if phase=="final":
        for task,method in verify()["selected"].items():
            family,k=method.split("-")
            for seed in SEEDS:
                name=ck_name(family,k,seed,32);m=Predictor(task,name,seed)
                if task=="short":hc,bc,yc,_=panel("calibration");m.reset(hc[:8])
                else:m.reset(h)
                with np.load(archive("calibration",task,name)) as z:
                    preds=[];error=0.
                    for j in range(1 if task=="short" else 9):
                        assert z["receipts"][j,2]==fingerprint(m.h)
                        q=m.issue(bc[:8] if task=="short" else None);preds.append(q)
                        assert z["receipts"][j,3]==fingerprint(q)
                        if task=="lttta":m.score_and_reveal(load_block(ids,j+1))
                    for j,q in enumerate(preds):
                        f,w=measures(q,yc[:8] if task=="short" else load_block(ids,j+1))
                        error=max(error,float(abs(f-z["frame"][:8,j]).max()),float(abs(w-z["window"][:8,j]).max()))
                    assert error==0.
                    results.append(dict(task=task,seed=seed,windows=len(preds),max_score_difference=error))
                calls+=m.native.calls
    return dict(protected_issue=True,duplicate_rejected=True,copied_measurement=True,frozen_native_parameters=sum(v.numel() for v in net.native.parameters()),exact_replays=results),calls


@torch.no_grad()
def coordinates():
    from .regional import Regional
    from .model import observed
    h,b,_,_=panel("validation");x=h[:2].double()
    haar=Regional("RSHRINK").haar.to(x)
    block=x.unflatten(2,(5,4));co=torch.einsum("nctkyx,lk->nctlyx",block,haar)
    restored=torch.einsum("nctlyx,lk->nctkyx",co,haar).reshape_as(x)
    flip=block.flip(3).reshape_as(x)
    full_rms=float((x-flip).square().mean().sqrt())
    pooled_diff=float((observed(x,True)-observed(flip,True)).abs().max())
    inverse_error=float((x-restored).abs().max())
    assert full_rms>1e-5 and pooled_diff<1e-12 and inverse_error<1e-7
    return dict(haar_inverse_max_absolute=inverse_error,within_group_reversal_physical_rms=full_rms,
                pooled_reversal_max_absolute=pooled_diff,time_coordinates_per_three_fields=[120,30])


def gradients():
    name=ck_name("unobserved","CARRY",337,32);net=Predictor("unobserved",name,337)
    net.reset(load_block(origins("validation")[:1],0));inputs=[]
    with torch.no_grad():
        for j in range(3):
            h=net.h.clone();p,b,_=net.base.issue(net.initial,h,j,net.prior);net.issue(b)
            inputs.append(tuple(x.cpu().double() for x in (h,b,p)))
    model=Closure("CARRY",32).double();model.load_state_dict(net.head.state_dict());model.eval()
    _,z,anchor,scale,_=model.correct(*inputs[0])
    initial=z.detach().requires_grad_();anchor=anchor.detach();scale=scale.detach()
    def fn(z):
        for args in inputs[1:]:q,z,_,_,_=model.correct(*args,z,anchor,scale)
        return q.square().sum()
    objective_value=fn(initial)
    grad,rate=torch.autograd.grad(objective_value,[initial,model.rates.bias])
    v=grad/grad.norm().clamp_min(1e-16);adj=float((grad*v).sum());assert adj>1e-12
    fd=[]
    with torch.no_grad():
        for eps in (1e-3,1e-4,1e-5):fd.append(float((fn(initial+eps*v)-fn(initial-eps*v))/(2*eps)))
    assert abs(fd[1]-adj)<max(abs(adj)*3e-4,1e-8)
    return dict(adjoint=adj,finite_difference=fd,rate_gradient_norm=float(rate.norm()),batch=1,windows=3,
                definition="conditional latent path with issued physical histories held fixed, head float64"),net.native.calls


def refit():
    # Independent, deterministic optimization replay on real fit windows.
    h,b,y,_=panel("fit");source=Predictor("short","REF",337);rng=torch.Generator().manual_seed(143)
    ids=torch.randint(len(h),(24,),generator=rng)
    h,b,y=[v[ids] for v in (h,b,y)];source.reset(h);p=source.issue(b)
    def run():
        torch.manual_seed(337);model=Closure("FULL",32).cuda()
        opt=torch.optim.AdamW(model.parameters(),lr=.00065,weight_decay=.002)
        for ix in range(12):
            s=torch.arange(ix,ix+4)%24
            q,*_=model.correct(h[s],b[s],p[s]);loss=objective(q,y[s])
            opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.);opt.step()
        with torch.no_grad():q,*_=model.correct(h[:4],b[:4],p[:4])
        return [v.detach().clone() for v in model.parameters()],q
    a,qa=run();other,qb=run();err=max(float((x-y).abs().max()) for x,y in zip(a,other))
    physical=float((qa-qb).abs().max())
    assert err<=2e-5 and physical<=2e-6,(err,physical)
    return dict(updates=12,real_fit_windows=24,max_parameter_difference=err,max_physical_difference=physical,
                exact=bool(err==0 and physical==0),parameter_tolerance=2e-5,physical_tolerance=2e-6,
                published_hashes=[fingerprint(qa),fingerprint(qb)]),source.native.calls


@torch.inference_mode()
def matched_refits():
    ids=origins("validation")[::2];h=load_block(ids,0);rows=[];calls=0
    for kind in ("RESET","CARRY"):
        name=ck_name("unobserved",kind,337,32);old=OUT/"pilots"/(kind+"-337-original65.pt")
        if not old.exists():continue
        net=Predictor("unobserved",name,337);net.reset(h);new=[net.issue() for _ in range(9)]
        ck=torch.load(old,map_location="cpu")
        diff=max(float((v.cpu()-ck["weights"][k]).abs().max()) for k,v in net.head.state_dict().items())
        net.head.load_state_dict(ck["weights"]);net.reset(h);original=[net.issue() for _ in range(9)]
        for j,(a,b) in enumerate(zip(new,original)):
            y=load_block(ids,j+1)
            rows.append(dict(kind=kind,step=65,block=j+1,parameter_max_diff=diff,physical_max_diff=float((a-b).abs().max()),
                 physical_rms_diff=float((a-b).square().mean().sqrt()),original_mse=float((b-y).square().mean()),refit_mse=float((a-y).square().mean())))
        calls+=net.native.calls
    return rows,calls


def main(phase):
    roles=["validation","calibration"]
    if phase=="final":verify();roles+=["cylinder","test"]
    with job("AUDIT-"+phase,"source","audit",dict(phase=phase),100) as cost:
        checks=arrays(roles);release,calls=release_and_replay(phase);cost["calls"]=calls
        if phase=="source":
            grad,g=gradients();calls+=g;cost["calls"]=calls
            repeat,r=refit();calls+=r;cost["calls"]=calls
            comparison,n=matched_refits();calls+=n;cost["calls"]=calls
            checks.update(conditional_gradient=grad,refit=repeat,matched_closed_loop_refits=comparison,coordinates=coordinates())
        dest=OUT/f"audit-{phase}.json";write(dest,dict(**checks,release=release))
        cost.update(result=dest.name,calls=calls)
if __name__=="__main__":
    parser=argparse.ArgumentParser();parser.add_argument("phase",choices=["source","final"]);main(parser.parse_args().phase)
