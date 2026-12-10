"""Measure fixed-weight rotation, state retention, and physical error utility."""
import argparse

import pandas as pd
import torch

from acquire_poitiers import sha_file,write
from fit_rotating import MODE,OUT as FIT,ROOT,STEPS,collect,model,prepare
from ridge_data import FOLDS,fold_arrays
from run_innovations import read_json
from sampling_context.score_context import boot,gain
from score_external import GZIP
from train_prefix import configure

OUT=ROOT/"mechanism"


def norm(a):
    return a.square().mean((1,2,3,4),keepdim=True).sqrt()


def same_energy(source,guide):
    z=source*(norm(guide)/norm(source).clamp_min(1e-12))
    torch.testing.assert_close(norm(z),norm(guide),atol=1e-8,rtol=1e-6)
    return z


def summary(t,location):
    p=[]
    for (domain,rate),x in pd.concat((t,t.assign(rate=0))).groupby(["domain","rate"]):
        for name,subset in (("all",x),("first",x[x.lead.eq(1)]),("early5",x[x.lead.le(5)]),("late5",x[x.lead.ge(16)])):
            fx=subset.groupby(["group","file","arm"]).mse.mean().unstack()
            assert len(fx)==16
            for a,b in (("nominal","frozen"),("nominal","no_rotation"),("nominal","no_rotation_equal_energy"),
                        ("nominal","opposite_equal_energy"),("nominal","unit_clock_equal_energy"),("nominal","reset"),("nominal","scrambled_backcast"),
                        ("oracle_scale","frozen"),("reset","frozen")):
                p.append(dict(domain=domain,rate=rate,scope=name,arm=a,reference=b,**boot(fx[[a,b]],gain)))
    q=pd.DataFrame(p)
    q.to_csv(location/"paired.csv",index=False)
    print(q.query("rate==0 & scope=='all'")[["domain","arm","reference","effect_pct","file_lo","file_hi"]].to_string(index=False),flush=True)


@torch.no_grad()
def audit(seed=42,outer=False):
    location=ROOT/"outer_mechanism" if outer else OUT
    location.mkdir(exist_ok=True)
    configure()
    torch.set_num_threads(4)
    data,_=prepare()
    original=FIT/("screen" if seed==42 else "multi")
    source_fits={d:ROOT/"outer_fit" if outer and d=="measured" else original for d in data}
    raw=[]
    state_log=[]
    for domain,p in data.items():
        fits=source_fits[domain]
        proof=read_json(fits/"receipt.json")
        for fold,g in enumerate(FOLDS):
            _,held=fold_arrays(p.rows,g)
            name=f"{domain}_{fold}_{seed}_{MODE}"
            assert proof["fits"][name]==sha_file(fits/name/"receipt.json")
            net=model(fits/name,STEPS[-1])
            x,base,target=collect(p,MODE,held)
            fixed=target-base
            normal,z,omega,rho=net(*x,MODE)
            removed=net(*x,MODE,"no_rotation")[0]
            reversed_=net(*x,MODE,"opposite")[0]
            fresh,_,_,_=net(*x,MODE,"reset")
            q,h,r=x
            single_step=net(q,h,torch.ones_like(r),MODE)[0]
            assert torch.equal(single_step[r==1],normal[r==1])
            # Two observed backcasts remain in the same slot. Only the error values move within each cut.
            h=h.clone()
            values=h[:,40:56].unflatten(1,(2,2,4))
            h[:,40:56]=values.roll(2,dims=3).flatten(1,3)
            moved=net(q,h,r,MODE)[0]
            cross=(normal*fixed).mean((1,2,3,4),keepdim=True)
            energy=normal.square().mean((1,2,3,4),keepdim=True)
            s=(cross/energy.clamp_min(1e-12)).clamp(0,1)
            update=dict(nominal=normal,frozen=torch.zeros_like(normal),no_rotation=removed,opposite=reversed_,
                        no_rotation_equal_energy=same_energy(removed,normal),
                        opposite_equal_energy=same_energy(reversed_,normal),
                        unit_clock_equal_energy=same_energy(single_step,normal),reset=fresh,
                        scrambled_backcast=moved,oracle_scale=s*normal)
            for arm,d in update.items():
                assert d.double().mean(2).abs().max()<5e-7
                cost=(fixed-d).square().mean((1,3,4))
                align=(fixed*d).mean((1,3,4))
                amp=d.square().mean((1,3,4))
                for j,e,a,v in zip(held,cost.tolist(),align.tolist(),amp.tolist()):
                    m=p.rows[j]
                    labels={k:m[k] for k in ("file","group","boundary","origin","rate")}
                    raw.extend(dict(labels,domain=domain,fold=fold,arm=arm,lead=k,mse=t,dot=u,energy=w)
                               for k,(t,u,w) in enumerate(zip(e,a,v),1))
            for j,a,b,variation,scale in zip(held,omega.abs().mean((1,3,4)).tolist(),rho.mean((1,3,4)).tolist(),
                                               z.var((1,3,4)).tolist(),s.flatten().tolist()):
                m=p.rows[j]
                labels={k:m[k] for k in ("file","group","boundary","origin","rate")}
                state_log.extend(dict(labels,domain=domain,fold=fold,lead=k,mean_abs_rotation=w,mean_keep=t,
                                      state_variance=v,oracle_scale=scale)
                                 for k,(w,t,v) in enumerate(zip(a,b,variation),1))
    t=pd.DataFrame(raw)
    t.to_csv(location/"lead_utility.csv.gz",index=False,compression=GZIP)
    pd.DataFrame(state_log).to_csv(location/"state_by_lead.csv",index=False)
    summary(t,location)
    hashes={d:sha_file(folder/"receipt.json") for d,folder in source_fits.items()}
    write(location/"receipt.json",dict(code=sha_file(__file__),fits=hashes,new_denoises=0,
          rows=len(t),oracle_used_only_for_one_scale=True,
          products={f.name:sha_file(f) for f in location.iterdir() if f.name!="receipt.json"}))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed",type=int,default=42)
    p.add_argument("--outer",action="store_true")
    args=p.parse_args()
    assert not args.outer or args.seed==42
    audit(args.seed,args.outer)
