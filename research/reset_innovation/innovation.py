"""Field innovations with nested trajectory cross-fitting and rank diagnostics."""
import time
import numpy as np
import pandas as pd
import torch
from .common import (PRIMARY,OUT,WEIGHTS,LAM,Bank,configure,folds,base_features,add_bias,patch,pixels,previous,
                     write_json)
from .matched import stats,fits,spatial,eye

def auxiliary(g,scale):
    # Standardization used in stored Grams cancels, including the ridge's change of units.
    # For each auxiliary model use the raw target RMS from its own training folds.
    own_ratio=float(torch.diagonal(g[-40:,-40:]).mean()/g[0,0])
    cols=[721+9*j+4 for j in range(40)]+list(range(1481,1521))
    reduced=g[:721,:721]
    chosen=list(range(721))+cols
    m=g[chosen][:,chosen]
    _,w,_=next(fits(m,721,slice(721,None),(.001*own_ratio,)))
    return w.float()

def aux_fields(w,z):
    value=spatial(z,w[1:])+w[0][None,:,None,None]
    a,g0=value.chunk(2,1)
    return a.reshape(len(z),2,20,32,64),g0.reshape(len(z),2,20,32,64)

def transfer(gram,lam,rank):
    # Unpenalized intercept; reduced rank in the centered, ridge-augmented input metric.
    g=gram/gram[0,0];d=len(g)-40
    x=g[0,1:d];y=g[0,d:]
    xx=g[1:d,1:d]-torch.outer(x,x);xy=g[1:d,d:]-torch.outer(x,y)
    e,v=torch.linalg.eigh((xx+xx.T)/2)
    z=v.T@xy
    inv=torch.where(e>e[-1]*1e-12,e.clamp_min(1e-30).rsqrt(),0.) if lam==0 else (e+lam).rsqrt()
    norm=inv[:,None]*z
    _,sing,right=torch.linalg.svd(norm,full_matrices=False)
    proj=right[:rank].T@right[:rank]
    w=v@(inv[:,None]*norm)@proj
    return torch.cat([(y-x@w)[None],w]),sing

def loss(g,w):
    d=len(w)
    numerator=torch.diagonal(g[d:,d:])-2*(w*g[:d,d:]).sum(0)+(w*(g[:d,:d]@w)).sum(0)
    return float(numerator.mean()/g[0,0])

def flow(h):
    # Descriptive conditioning variable known at issue time, in physical units.
    return (h-h.mean(2,keepdim=True)).square().mean((1,2,3,4)).sqrt()

def block_moments(bank,indices,aux,mu,s,bounds):
    g=torch.zeros(3,401,401,dtype=torch.float64,device="cuda")
    errA=errR=0.
    for ix in np.array_split(indices,(len(indices)+5)//6):
        h,b,m,_=bank.inputs(ix,1)
        a,g0=aux_fields(aux,base_features(h,b,mu,s))
        u=m[:,0]/s-a;v=(bank.y[ix]-b)/s-g0
        z=add_bias(torch.cat([patch(u.flatten(1,2)),pixels(v)],1)).double()
        states=torch.bucketize(flow(h),bounds).repeat_interleave(2048)
        for i in range(3):
            sample=z[states==i];g[i].addmm_(sample.T,sample)
        errA+=float(u.square().mean())*len(ix);errR+=float((m[:,0]/s).square().mean())*len(ix)
    return g,errA*s*s/len(indices),errR*s*s/len(indices)

def run(back,diagnostics_only=False):
    start=time.perf_counter()
    groups,_=stats(back);total=sum(groups)
    train,val=Bank("fit",back),Bank("val",back)
    ck=previous(back);mu=ck["mu"].cuda();s=ck["scale"]
    f=folds();ids=[np.asarray([i for i in train.warm if f[train.meta[i][0]]==j]) for j in range(5)]
    levels=flow(train.h[train.warm]);bounds=torch.quantile(levels,levels.new_tensor([1/3,2/3]))
    outer=[];nested=[];outer_gate=[];diag=[];selection=[];gate_records=[]
    for j,ix in enumerate(ids):
        aj=auxiliary(total-groups[j],s)
        group,am,rm=block_moments(train,ix,aj,mu,s,bounds)
        outer.append(group)
        diag.append(dict(back=back,outer=j,role="OOF_aux",A_mse=am,previous_power=rm,fold_files=len(set(train.meta[i][0] for i in ix))))
        # Increment training also excludes the entire outer test fold. Inner auxiliary
        # fits omit both that fold and the trajectory on which innovations are formed.
        allowed=np.concatenate([indices for k,indices in enumerate(ids) if k!=j])
        inner_bounds=torch.quantile(flow(train.h[allowed]),levels.new_tensor([1/3,2/3]))
        outer_gate.append(block_moments(train,ix,aj,mu,s,inner_bounds)[0])
        pool=torch.zeros_like(group)
        for k,inner in enumerate(ids):
            if k!=j:
                ai=auxiliary(total-groups[j]-groups[k],s)
                pool+=block_moments(train,inner,ai,mu,s,inner_bounds)[0]
        nested.append(pool)
    afinal=auxiliary(total,s);vg,am,rm=block_moments(val,val.warm,afinal,mu,s,bounds)
    diag.append(dict(back=back,outer=-1,role="validation_aux",A_mse=am,previous_power=rm,fold_files=10))
    tr=sum(outer).sum(0)
    for rank in (1,4,12,40):
        values=[]
        for lam in LAM:
            w,singular=transfer(tr,lam,rank)
            score=loss(vg.sum(0),w)*s*s
            selection.append(dict(rank=rank,ridge=lam,train_mse=loss(tr,w)*s*s,val_mse=score,
                             spectral_energy=float(singular[:rank].square().sum()/singular.square().sum())))
            values.append((score,lam,w))
        _,lam,w=min(values,key=lambda item:item[0])
        method=f"innovation{rank}"
        if not diagnostics_only:torch.save(dict(method=method,scale=s,mu=mu.cpu(),aux=afinal.cpu(),transfer=w.float().cpu(),rank=rank,ridge=lam,
                  parameters=721*80+40+(360+40-rank)*rank),WEIGHTS/f"{back}-{method}.pt")
        for j,(hold,inner) in enumerate(zip(outer,nested)):
            # Fixed ridge on nested outer evaluation, independent of all validation decisions.
            allowed=total-groups[j]
            fixed=.001*float(allowed[-40:,-40:].diagonal().mean()/allowed[0,0])
            weights,_=transfer(inner.sum(0),fixed,rank)
            if rank==1:
                hold_states=outer_gate[j]
                n=hold_states[:,0,0].sum().item()
                gated=sum(loss(hold_states[k],transfer(inner[k],fixed,rank)[0])*float(hold_states[k,0,0])/n for k in range(3))
                gate_records.append(dict(role="nested",fold=j,ridge=fixed,rank=rank,
                        fixed_mse=loss(hold.sum(0),weights)*s*s,gated_mse=gated*s*s))
            for state,g in enumerate(hold):
                if g[0,0]==0:continue
                diag.append(dict(back=back,outer=j,role="nested_holdout",rank=rank,state=state,ridge=fixed,
                    points=int(g[0,0]),G0_mse=float(torch.diagonal(g[-40:,-40:]).mean()/g[0,0])*s*s,
                    corrected_mse=loss(g,weights)*s*s))
    # Same rank-one class within each of three source-derived flow-energy strata.
    # For nested scoring, both boundaries and maps exclude the complete outer fold.
    by_state=sum(outer);candidates=[]
    for lam in LAM:
        weights=[transfer(g,lam,1)[0] for g in by_state]
        vm=sum(loss(g,w)*float(g[0,0]/vg[:,0,0].sum()) for g,w in zip(vg,weights))*s*s
        gm=loss(vg.sum(0),transfer(tr,lam,1)[0])*s*s
        gate_records.append(dict(role="val",fold=-1,ridge=lam,rank=1,fixed_mse=gm,gated_mse=vm))
        candidates.append((vm,lam,weights))
    vm,lam,ws=min(candidates,key=lambda t:t[0]);d=pd.DataFrame(gate_records)
    nested_wins=int((d.query("role=='nested'").gated_mse<d.query("role=='nested'").fixed_mse).sum())
    promote=bool(nested_wins>=4 and vm<d.query("role=='val'").fixed_mse.min())
    torch.save(dict(aux=afinal.cpu(),weights=torch.stack(ws).float().cpu(),bounds=bounds.cpu(),ridge=lam,
        mu=ck["mu"],scale=s),OUT/f"gate-{back}.pt")
    d.to_csv(OUT/f"gate-{back}.csv",index=False)
    write_json(OUT/f"gate-{back}.json",dict(promote=promote,nested_wins=nested_wins,selected_ridge=lam,
        rule="Advance on lower source validation MSE than best fixed rank one and at least four of five nested fold wins."))
    pd.DataFrame(diag).to_csv(OUT/f"crossfit-{back}.csv",index=False)
    pd.DataFrame(selection).to_csv(OUT/f"innovation-{back}.csv",index=False)
    if not diagnostics_only:write_json(OUT/f"cost-{back}.json",dict(crossfit_seconds=time.perf_counter()-start,flow_bounds=bounds.tolist(),
                 auxiliary_ridge=.001,final_auxiliary_indices=len(train.warm),oof_rows=sum(map(len,ids))))

def predict(w,h,b,r):
    z=base_features(h,b,w["mu"],w["scale"])
    a,g=aux_fields(w["aux"],z)
    if w["method"]=="g0":return g*w["scale"]
    u=r/w["scale"]-a
    if "left" in w:
        latent=spatial(u.flatten(1,2),w["left"])
        t=torch.nn.functional.conv2d(latent,w["right"].T[:,:,None,None],w["offset"])
    else:
        coef=w["transfer"];t=spatial(u.flatten(1,2),coef[1:])+coef[0][None,:,None,None]
    return (g+t.reshape_as(b))*w["scale"]

if __name__=="__main__":
    configure()
    for back in PRIMARY:run(back,diagnostics_only="--diagnostics-only" in __import__("sys").argv)
