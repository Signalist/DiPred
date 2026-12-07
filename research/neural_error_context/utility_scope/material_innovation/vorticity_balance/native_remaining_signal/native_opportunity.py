"""Truth-assisted bounds on additional Native directions. No model fitting."""
from pathlib import Path

import pandas as pd
import torch

from acquire_poitiers import sha_file, write
from external_ridge import BASE_TARGET, POINT_ISSUE
from load_signal import ROOT, measured_batches, poitiers_batches, source_provenance
from sampling_context.score_context import boot, gain
from score_external import GZIP

OUT = ROOT/"opportunity"
ARMS = ("native_raw","native_unique","historical_unique")
FIELDS = ("full","dynamic")
MODES = ("raw_action","window_positive","patch_positive","patch4_positive","patchlead_positive",
         "patch_signed","patchlead_signed")
METADATA = ["file","group","origin","rate"]


def tiles(field):
    n,c,t,h,w=field.shape
    assert h%8==0 and w%8==0
    return field.permute(0,2,3,4,1).reshape(n,t,h//8,8,w//8,8,c).permute(0,1,2,4,3,5,6).reshape(n,t,-1,64*c)


def center(field):
    return field-field.mean(2,keepdim=True)


def direction_space(historical, reference):
    unit1=historical/historical.norm(dim=-1,keepdim=True).clamp_min(1e-10)
    second=reference-(reference*unit1).sum(-1,keepdim=True)*unit1
    unit2=second/second.norm(dim=-1,keepdim=True).clamp_min(1e-10)
    return unit1,unit2


def extract(d, basis):
    return d-sum((d*u).sum(-1,keepdim=True)*u for u in basis)


def moments(batch, scope):
    mask=batch.mask[:,None]
    base=batch.anchor.double()
    arrays=[v.double()-base for v in (batch.target,batch.upstream,batch.strict,batch.native,batch.competitors["persistence"])]
    if scope=="dynamic":
        mask=mask.all(2,keepdim=True).expand_as(mask)
        arrays=[center(q) for q in arrays]
    e,h,s,b,p=(tiles(q*mask) for q in arrays)
    basis=direction_space(h,s)
    extra=extract(b,basis)
    history=extract(p,basis)
    for candidate in (extra,history):
        for axis in basis:
            assert (candidate*axis).sum(-1).abs().max()<1e-7
    count=mask.sum((1,3,4))[:,:,None]*2
    tables={}
    for arm,d in zip(ARMS,(b,extra,history)):
        dot=(e*d).sum(-1)/count
        energy=d.square().sum(-1)/count
        assert torch.isfinite(dot).all() and torch.isfinite(energy).all()
        tables[arm]=(dot,energy)
    return e.square().sum((-2,-1))/count.squeeze(-1), tables


def optimize(dot, energy, mode):
    if mode=="raw_action":
        return torch.ones_like(dot)
    n,t,p=dot.shape
    if mode=="window_positive":
        d=dot.sum((1,2),keepdim=True)
        e=energy.sum((1,2),keepdim=True)
    elif mode in ("patch_positive","patch_signed"):
        d=dot.sum(1,keepdim=True)
        e=energy.sum(1,keepdim=True)
    elif mode=="patch4_positive":
        d=dot.reshape(n,5,4,p).sum(2,keepdim=True)
        e=energy.reshape(n,5,4,p).sum(2,keepdim=True)
    else:
        d,e=dot,energy
    a=(d/e.clamp_min(1e-18)).clamp(-1 if mode.endswith("_signed") else 0,1)
    if mode=="patch4_positive":
        return a.expand(n,5,4,p).reshape_as(dot)
    return a


def score_one(domain, seed, batch):
    result=[]
    for scope in FIELDS:
        mse,tables=moments(batch,scope)
        for arm,(d,g) in tables.items():
            for mode in MODES:
                a=optimize(d,g,mode)
                inner=(2*a*d).sum(-1)
                energy=(a.square()*g).sum(-1)
                net=inner-energy
                if mode!="raw_action":
                    assert net.sum(1).min()>-1e-12
                values=torch.stack((mse, mse-net, inner, energy, net),dim=-1).cpu().tolist()
                for row, earlier in zip(batch.rows,values):
                    assert len(earlier)==20
                    context={k:row[k] for k in METADATA}
                    for lead, v in enumerate(earlier,1):
                        result.append(dict(domain=domain,seed=seed,field=scope,arm=arm,mode=mode,lead=lead,
                                           **context,**dict(zip(("baseline","oracle_mse","alignment","energy","net"),v))))
    return result


def summarize(raw):
    result=[]
    combined=pd.concat([raw,raw.assign(rate=0)],ignore_index=True)
    for (domain,scope,rate,mode),frame in combined.groupby(["domain","field","rate","mode"]):
        for section, subgroup in (("all",frame),("early5",frame[frame.lead.le(5)]),("late5",frame[frame.lead.ge(16)])):
            files=subgroup.groupby(["group","file","arm"])[["baseline","oracle_mse","alignment","energy","net"]].mean()
            for arm in ARMS:
                pairs=files.xs(arm,level="arm")
                data=boot(pairs[["oracle_mse","baseline"]],gain)
                result.append(dict(domain=domain,field=scope,rate=rate,mode=mode,leads=section,
                                   arm=arm,reference="frozen_history",**data,
                                   alignment=pairs.alignment.mean(),energy=pairs.energy.mean(),net=pairs.net.mean()))
            wide=files.oracle_mse.unstack()
            data=boot(wide[["native_unique","historical_unique"]],gain)
            result.append(dict(domain=domain,field=scope,rate=rate,mode=mode,leads=section,
                               arm="native_unique",reference="historical_unique",**data))
    return pd.DataFrame(result)


def main():
    torch.set_num_threads(4)
    OUT.mkdir(exist_ok=True)
    raw=[]
    for iterator in (measured_batches(),poitiers_batches()):
        for domain,seed,batch in iterator:
            raw.extend(score_one(domain,seed,batch))
            print(domain,seed,len(batch.rows),"scored",flush=True)
    table=pd.DataFrame(raw)
    ids=["domain","file","origin","rate","field","seed","arm","mode"]
    assert table.groupby(ids).lead.nunique().eq(20).all()
    assert not table.duplicated([*ids,"lead"]).any()
    table.to_csv(OUT/"lead_oracle.csv.gz",index=False,compression=GZIP)
    outcome=summarize(table)
    outcome.to_csv(OUT/"paired.csv",index=False)
    write(OUT/"receipt.json",dict(code=sha_file(Path(__file__)),loader=sha_file(ROOT/"load_signal.py"),
                                  protocol=sha_file(ROOT/"PROTOCOL.md"),source=source_provenance(),
                                  external_target=sha_file(BASE_TARGET),external_issue=sha_file(POINT_ISSUE),
                                  new_denoises=0,measurements=len(table),
                                  products={v.name:sha_file(v) for v in OUT.glob("*.csv*")}))
    print(outcome.query('rate==0 and leads=="all" and reference=="frozen_history" and arm=="native_unique"')
          [["domain","field","mode","effect_pct"]].to_string(index=False))


if __name__=="__main__":
    main()
