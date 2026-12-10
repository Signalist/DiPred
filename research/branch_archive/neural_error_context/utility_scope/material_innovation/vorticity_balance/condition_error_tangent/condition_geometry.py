"""Score the extra span of three condition responses on previously used data."""
import pandas as pd
import torch

from acquire import fingerprint
from acquire_poitiers import sha_file,write
from condition_issue import RECEIPT, ROOT, load_tangents
from load_signal import measured_fold,source_provenance
from native_opportunity import center,direction_space,extract,optimize,tiles
from ridge_data import FOLDS,fold_arrays
from sampling_context.score_context import boot,gain
from scale_screen import binding
from score_external import GZIP

OUT=ROOT/"geometry"
ARMS=("aligned","mistimed","motion","point_change")
MODES=("window_positive","patch_positive","patch4_positive","patch_signed","patchlead_signed")


def history_bank(batch,transform):
    v=batch.anchor
    h,p,b=(tiles(transform(q-v).double()) for q in (batch.upstream,batch.strict,batch.native))
    fixed=direction_space(h,p)
    q=extract(b,fixed)
    return (*fixed,q/q.norm(dim=-1,keepdim=True).clamp_min(1e-10))


def preserved(v):
    return v


@torch.no_grad()
def evaluate(batch,derivatives):
    motion=torch.cat((batch.native[:,:,:1]-batch.observed[:,:,-1:],batch.native.diff(dim=2)),2)
    directions=dict(derivatives,point_change=motion)
    result=[]
    for scope, transform in (("full",preserved),("dynamic",center)):
        basis=history_bank(batch,transform)
        e=tiles(transform(batch.target-batch.anchor).double())
        vectors={a:extract(tiles(transform(v).double()),basis) for a,v in directions.items()}
        strengths={a:v.square().mean(-1,keepdim=True).sqrt() for a,v in vectors.items()}
        live=torch.stack([x>1e-6 for x in strengths.values()]).all(0)
        for name in ARMS:
            d=vectors[name]
            for q in basis:
                assert (d*q).sum(-1).abs().max().item()<1e-7
            unit=torch.where(live,d/strengths[name].clamp_min(1e-6)*.05,torch.zeros_like(d))
            den=e.shape[-1]*e.shape[-2]
            dot=(e*unit).sum(-1)/den
            energy=unit.square().sum(-1)/den
            error=e.square().sum((-2,-1))/den
            for mode in MODES:
                a=optimize(dot,energy,mode)
                net=(2*a*dot-a.square()*energy).sum(-1)
                assert net.sum(1).min().item()>-1e-13
                scores=torch.stack((error,error-net,net,live.squeeze(-1).double().mean(-1)),2).cpu()
                for row,measured in zip(batch.rows,scores.tolist()):
                    attrs={k:row[k] for k in ("file","group","origin","rate")}
                    result.extend(dict(lead=j,field=scope,arm=name,mode=mode,**attrs,
                                       base=base,oracle=oracle,net=value,shared_active=active)
                                  for j,(base,oracle,value,active) in enumerate(measured,1))
    return result


def summaries(raw):
    result=[]
    for (field,mode),p in raw.groupby(["field","mode"]):
        for r,x in ((0,p),*p.groupby("rate")):
            for term,y in (("all",x),("early5",x[x.lead.le(5)]),("late5",x[x.lead.ge(16)])):
                tall=y.groupby(["group","file","arm"])[["base","oracle","shared_active"]].mean()
                wide=tall.oracle.unstack()
                base=tall.base.xs("aligned",level="arm")
                for name in ARMS:
                    z=boot(pd.DataFrame({"oracle":wide[name],"base":base}),gain)
                    result.append(dict(field=field,mode=mode,rate=r,leads=term,arm=name,reference="fixed_history",**z))
                for foil in [k for k in ARMS if k!="aligned"]:
                    result.append(dict(field=field,mode=mode,rate=r,leads=term,arm="aligned",reference=foil,
                                       **boot(wide[["aligned",foil]],gain)))
    return pd.DataFrame(result)


def main():
    torch.set_num_threads(4)
    blob,y,frozen=binding()
    cues=load_tangents()
    assert blob["rows"]==cues["rows"] and [fingerprint(x) for x in blob["x"]]==cues["observations"]
    raw=[]
    for n,groups in enumerate(FOLDS):
        _,indices=fold_arrays(blob["rows"],groups)
        material=measured_fold(blob,y,frozen,n,42,True,"held")
        vectors={k:v[indices].cuda() for k,v in cues["fields"].items()}
        raw.extend(evaluate(material,vectors))
        print(n,len(indices),"windows",flush=True)
    table=pd.DataFrame(raw)
    keys=["file","origin","rate","field","arm","mode"]
    assert table.groupby(keys).lead.nunique().eq(20).all() and not table.duplicated([*keys,"lead"]).any()
    OUT.mkdir(exist_ok=True)
    table.to_csv(OUT/"oracle_physical_leads.csv.gz",index=False,compression=GZIP)
    summ=summaries(table)
    summ.to_csv(OUT/"paired.csv",index=False)
    write(OUT/"receipt.json",dict(code=sha_file(__file__),issue=sha_file(RECEIPT),history=source_provenance(),
          methods=list(ARMS),rows=len(table),shared_activity=float(table.shared_active.mean()),new_denoises=0,
          products={x.name:sha_file(x) for x in OUT.glob("*.csv*")}))
    print(summ.query('rate==0 and mode=="patch4_positive" and leads=="all" and arm=="aligned"')
          [["field","reference","effect_pct","file_lo","file_hi"]].to_string(index=False))


if __name__=="__main__":
    main()
