"""Measure component opportunity without treating boundary conventions as physics."""
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import torch

from acquire_poitiers import sha_file,write
from hodge_dataset import load
from hodge_projector import adjoint,bounded,gradient,metric,periodic
from issue_centres import OUTPUT as SOURCE
from observed_attention import rows as measure
from sampling_context.score_context import boot,gain
from score_external import GZIP
from train_prefix import configure

ROOT=Path(__file__).resolve().parent
OUT=ROOT/"oracle"
DONORS=("native","history","shifted")
COMPONENTS=("transverse","gradient","joint")
ALL_ARMS=tuple(f"{k}_{mode}" for k in DONORS for mode in COMPONENTS)
FIELDS=("window","lead")


def center(a):
    return a-a.mean(2,keepdim=True)


def power(v):
    return v.square().mean((1,2,3,4))


def choose(e,d,mode):
    if mode=="window":
        dims=(1,2,3,4)
        w=(e*d).sum(dims,keepdim=True)/d.square().sum(dims,keepdim=True).clamp_min(1e-20)
        return w*d
    # Normal equations after zero-window-mean projection of each action.
    z=d.transpose(1,2).flatten(2)
    vv=z@z.transpose(1,2)
    system=torch.diag_embed(vv.diagonal(dim1=-2,dim2=-1))-vv/d.shape[2]
    target=(e*d).sum((1,3,4)).unsqueeze(2)
    coeff=(torch.linalg.pinv(system,hermitian=True,rcond=1e-9)@target).squeeze(2)
    return center(coeff[:,None,:,None,None]*d)


def crop(e):
    return e[...,2:-2,2:-2]


@torch.no_grad()
def verify(field,other,spacing):
    g=bounded(field,spacing)
    trans=field-g
    ratio=metric(field,spacing)
    orth=(g*trans).sum((1,2,3,4)).abs()/(field.square().sum((1,2,3,4)).clamp_min(1e-15))
    norm=(bounded(g,spacing)-g).norm()/g.norm().clamp_min(1e-15)
    residual=(adjoint(trans,ratio)).norm()/adjoint(field,ratio).norm().clamp_min(1e-15)
    a=(bounded(field,spacing)*other).sum()
    b=(field*bounded(other,spacing)).sum()
    assert (a-b).abs()<=1e-9*field.norm()*other.norm()
    mass=(gradient(other[:,0],ratio)*field).sum()
    transform=(other[:,0]*adjoint(field,ratio)).sum()
    torch.testing.assert_close(mass,transform,rtol=1e-10,atol=1e-10)
    assert norm<1e-10 and residual<1e-10 and orth.max()<1e-10
    return [float(orth.max()),float(norm),float(residual)]


@torch.no_grad()
def evaluate(batch,scope,project):
    true=batch.target.double()
    c=batch.base.double()
    e=true-c
    residual=center(e)
    eg=project(residual,batch.spacing)
    et=residual-eg
    original=power(e)
    torch.testing.assert_close(power(residual),power(et)+power(eg),rtol=1e-10,atol=1e-13)
    obs=center(batch.x.double())
    raw={}
    raw["native"]=center(batch.native.double()-c)
    raw["history"]=center(batch.carrier.double()-c)
    raw["shifted"]=raw["native"].roll((16,32),dims=(-2,-1))
    policy={}
    for donor,d in raw.items():
        g=project(d,batch.spacing)
        t=d-g
        ug=choose(eg,g,scope)
        ut=choose(et,t,scope)
        arms={f"{donor}_transverse":ut,f"{donor}_gradient":ug,f"{donor}_joint":ut+ug}
        for arm,delta in arms.items():
            assert delta.mean(2).abs().max()<1e-10
            policy[arm]=(c+delta).cpu()
        risk=power(e-ug-ut)
        linear=power(e-ug)+power(e-ut)-original
        torch.testing.assert_close(risk,linear,rtol=1e-9,atol=1e-12)
    policy["frozen_base"]=c.cpu()
    context=SimpleNamespace(rows=batch.rows,target=true.cpu(),mask=torch.ones_like(true[:,0],device="cpu",dtype=torch.bool))
    r=measure(context,policy,0,0)
    interior={arm:(crop(v-true.cpu())).square().mean((1,3,4)) for arm,v in policy.items()}
    for i,entry in enumerate(r):
        window=(i//20)%len(true)
        mark=batch.rows[window]
        entry.update(boundary=mark["boundary"],interior_mse=interior[entry["arm"]][window,entry["lead"]-1].item())
    source=power(obs)
    dpoints=torch.stack((power(eg),power(et),power(project(obs,batch.spacing)),source,
                         power(project(raw["native"],batch.spacing)),power(raw["native"]),
                         power(project(raw["history"],batch.spacing)),power(raw["history"])),dim=1)
    return r,dpoints.cpu().tolist()


def summary(raw):
    comparisons=[(x,"frozen_base") for x in ALL_ARMS]
    comparisons+=[(f"native_{kind}",f"history_{kind}") for kind in COMPONENTS]
    comparisons+=[(f"native_{kind}",f"shifted_{kind}") for kind in COMPONENTS]
    result=[]
    for (d,k,s,rate),f in pd.concat((raw,raw.assign(rate=0))).groupby(["modality","projector","scope","rate"]):
        for metric in ("mse","dynamic","interior_mse"):
            block=f.groupby(["file","group","arm"])[metric].mean().unstack()
            assert len(block)==16
            for a,b in comparisons:
                result.append(dict(domain=d,projector=k,scope=s,rate=rate,metric=metric,arm=a,reference=b,
                                   **boot(block[[a,b]],gain)))
    p=pd.DataFrame(result)
    p.to_csv(OUT/"paired.csv",index=False)
    print(p.query('rate==0 and metric=="mse" and ((reference=="frozen_base" and scope=="window") or (scope=="window" and reference=="history_joint"))')
          .query('arm in ["native_transverse","native_gradient","native_joint","history_joint"]')
          [["domain","projector","scope","arm","reference","effect_pct","file_lo","file_hi"]].to_string(index=False),flush=True)


def main():
    configure()
    torch.set_num_threads(4)
    OUT.mkdir(exist_ok=True)
    panels,data=load()
    all_scores,split,numeric=[],[],[]
    clues=("gradient_error","transverse_error","gradient_observed","observed","gradient_native","native","gradient_history","history")
    for domain,p in panels.items():
        numeric.append(dict(domain=domain,**dict(zip(("orthogonal","idempotent","relative_adjoint_residual"),
                         verify(p.x[:2].double(),p.native[:2].double(),p.spacing[:2])))))
        for j in range(0,len(p.rows),4):
            ix=slice(j,j+4)
            q=SimpleNamespace(rows=p.rows[ix],**{k:getattr(p,k)[ix] for k in ("target","base","native","carrier","x","spacing")})
            for name,projection in (("bounded",bounded),("periodic",periodic)):
                for scope in FIELDS:
                    r,parts=evaluate(q,scope,projection)
                    all_scores.extend(dict(x,modality=domain,projector=name,scope=scope) for x in r)
                    if scope=="window":
                        for row,a in zip(q.rows,parts):
                            split.append(dict(modality=domain,projector=name,
                                 **{k:row[k] for k in ("file","group","rate","boundary","origin")},**dict(zip(clues,a))))
        print(domain,"projection verified",flush=True)
    raw=pd.DataFrame(all_scores)
    assert len(raw)==128*20*2*2*(len(ALL_ARMS)+1)
    raw.to_csv(OUT/"physical_leads.csv.gz",index=False,compression=GZIP)
    pd.DataFrame(split).to_csv(OUT/"window_components.csv",index=False)
    pd.DataFrame(numeric).to_csv(OUT/"numerics.csv",index=False)
    summary(raw)
    write(OUT/"receipt.json",dict(code=sha_file(__file__),contract=sha_file(ROOT/"PROTOCOL.md"),
          projection=sha_file(ROOT/"hodge_projector.py"),issued=sha_file(SOURCE),metadata=data,new_denoises=0,
          rows=len(raw),targets_used_for_oracle=True,products={p.name:sha_file(p) for p in OUT.glob("*.csv*")}))


if __name__=="__main__":
    main()
