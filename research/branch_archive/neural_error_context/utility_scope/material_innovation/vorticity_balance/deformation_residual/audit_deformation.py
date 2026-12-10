"""Compare local space-time directions outside the existing forecast-library span."""
import numpy as np
import pandas as pd
import torch

from acquire_poitiers import sha_file,write
from deformation_data import LIBRARY,ROOT,load
from score_external import GZIP
from train_prefix import configure

OUT=ROOT/"diagnostic"
ANCHORS=("prior_final","ordinary_logit")
ARMS=("native_mixed","history_mixed","shift_mixed","reverse_mixed")


def derivative(x,axis):
    n=x.size(axis)
    k=torch.arange(n,device=x.device)
    return (x.index_select(axis,(k+1).clamp_max(n-1))-x.index_select(axis,(k-1).clamp_min(0)))*.5


def anomaly(z):
    return z-z.mean(dim=2,keepdim=True)


def tiles(f):
    b,c,t,h,w=f.shape
    return f.reshape(b,c,t,h//8,8,w//8,8).permute(0,3,5,1,2,4,6).reshape(b,-1,c*t*64)


def observed_motion(x,rate):
    visible=torch.where(rate[:,None,None,None,None].eq(1),x[:,:,1::2],x[:,:,-10:])
    deltas=visible.diff(dim=2)
    return tiles(deltas).square().mean(2).sqrt()


def span(reference):
    """Orthonormal rows with numerical inactive modes set to zero."""
    gram=reference@reference.transpose(-1,-2)
    values,coeff=torch.linalg.eigh(gram)
    active=values>values[...,-1:].clamp_min(1e-13)*1e-8
    inverse=values.clamp_min(1e-20).rsqrt()*active
    directions=(coeff*inverse.unsqueeze(-2)).transpose(-1,-2)@reference
    return directions,active.sum(dim=-1)


def outside(v,q):
    return v-((v.unsqueeze(-2)@q.transpose(-1,-2))@q).squeeze(-2)


def unit(z):
    length=z.square().mean(-1).sqrt()
    active=length.gt(1e-8)
    return z/(length.clamp_min(1e-8).unsqueeze(-1))*active.unsqueeze(-1),active


def dot(u,v):
    return (u*v).mean(-1)


def oracle_gain(e,axis,range_):
    cross=dot(e,axis)
    alpha=cross.clamp(-range_,range_)
    return 2*alpha*cross-alpha.square(),cross.square()


def warp_directions(base,z,history,library,x,r):
    space=torch.stack([tiles(anomaly(f-base)) for f in library],dim=2).double()
    q,rank=span(space)
    a,valid_a=unit(outside(tiles(anomaly(derivative(z,3))).double(),q))
    y=outside(tiles(anomaly(derivative(z,2))).double(),q)
    b,valid_b=unit(y-dot(y,a).unsqueeze(-1)*a)
    native=derivative(derivative(z,2),3)
    h=derivative(derivative(history,2),3)
    options=[native,h,native.roll(8,4),native.flip(2)]
    axes=[]
    allowed=[]
    for v in options:
        f=outside(tiles(anomaly(v)).double(),q)
        f=f-dot(f,a).unsqueeze(-1)*a-dot(f,b).unsqueeze(-1)*b
        k,ok=unit(f)
        axes.append(k)
        allowed.append(ok)
    share=torch.stack(allowed).all(0)&valid_a&valid_b
    return (a,b),[d*share.unsqueeze(-1) for d in axes],share,rank


def frame_panel(data,role,meta,view):
    ref=data["refs"]
    for i in range(0,len(meta),6):
        s=slice(i,min(i+6,len(meta)))
        rows=meta.iloc[s]
        x=data["x"][s].cuda()
        y=data["y"][s].cuda()
        r=torch.tensor(rows.rate.to_list(),device="cuda")
        motion=observed_motion(x,r).double()
        values={k:v[s].cuda() for k,v in ref.items()}
        if view=="common":
            t=torch.where(r[:,None].eq(1),torch.arange(1,20,2,device="cuda"),torch.arange(10,device="cuda"))
            gather=lambda a:a.gather(2,t[:,None,:,None,None].expand(-1,2,-1,32,64))
            y=gather(y)
            values={k:gather(v) for k,v in values.items()}
        refs={k:(v-y).square().mean((1,2,3,4)).tolist() for k,v in values.items()}
        if "additional_reference" in data:
            other=data["additional_reference"][:,s].cuda()
            if view=="common":
                other=torch.stack([gather(p) for p in other])
            refs["motion_fit_clock"]=(other-y).square().mean((0,2,3,4,5)).tolist()
        for row,z0 in zip(rows.to_dict("records"),zip(*refs.values())):
            yield dict(row,view=view,kind="reference",**dict(zip(refs,z0)))
        for anchor in ANCHORS:
            base=values[anchor]
            y0=tiles(anomaly(y-base)).double()
            library=[values[k] for k in LIBRARY if k!=anchor]
            direct,arms,share,rank=warp_directions(base,values["native"],values["fixed_H"],library,x,r)
            loss=tiles(y-base).square().mean((1,2)).tolist()
            dynamic=y0.square().mean((1,2)).tolist()
            common_base=[oracle_gain(y0,v,motion)[0].mean(1) for v in direct]
            for name,axis in zip(ARMS,arms):
                term,upper=oracle_gain(y0,axis,motion)
                d=dot(y0,axis).mean(1)
                values_=zip(rows.to_dict("records"),loss,dynamic,*(v.tolist() for v in (sum(common_base),term.mean(1),upper.mean(1),
                                      d,share.double().mean(1),rank.double().mean(1))))
                for row,ref_mse,dmse,direct_u,extra,hi,signed,active,dim in values_:
                    yield dict(row,view=view,kind="oracle",anchor=anchor,arm=name,baseline=ref_mse,dynamic=dmse,
                               direct=direct_u,extra=extra,unbounded_extra=hi,mean_dot=signed,active_fraction=active,rank_library=dim)


def meta(data):
    x=data["x"]
    m=pd.DataFrame(data["rows"])
    m["frequency_hz"]=m.frequency_hz.astype(float)
    rate=torch.tensor(m.rate.tolist())
    m["observed_motion_m_s"]=observed_motion(x,rate).square().mean(1).sqrt().numpy()
    return m


def paired(q):
    outputs=[]
    for (role,view,anchor,condition),d in q.groupby(["role","view","anchor","condition"]):
        if not len(d):
            continue
        base=d.groupby(["file","arm"])[["baseline","extra","dynamic","direct","unbounded_extra"]].mean().unstack("arm")
        b=base["baseline"][ARMS[0]].to_numpy()
        draw=np.random.default_rng(2041).integers(0,len(b),size=(2400,len(b)))
        for label in ARMS:
            values=base["extra"][label].to_numpy()
            if label==ARMS[0]:
                benefit=values
                control="no_mixed_axis"
            else:
                benefit=base["extra"][ARMS[0]].to_numpy()-values
                control=label
            bootstrap=100*benefit[draw].mean(1)/b[draw].mean(1)
            outputs.append(dict(role=role,view=view,anchor=anchor,condition=condition,control=control,files=len(b),
                                gain_pct=100*benefit.mean()/b.mean(),file_lo=np.quantile(bootstrap,.025),file_hi=np.quantile(bootstrap,.975),
                                native_axis_pct=100*base["extra"][ARMS[0]].mean()/b.mean(),
                                compared_axis_pct=100*values.mean()/b.mean(),direct_axis_pct=100*base["direct"][ARMS[0]].mean()/b.mean(),
                                native_axis_unbounded_pct=100*base["unbounded_extra"][ARMS[0]].mean()/b.mean()))
    return pd.DataFrame(outputs)


@torch.inference_mode()
def main():
    configure()
    torch.set_num_threads(4)
    OUT.mkdir(exist_ok=True)
    raw=load()
    known={k:meta(v) for k,v in raw.items()}
    fit=known["sim_fit"]
    freq=float(fit.drop_duplicates("file").frequency_hz.median())
    amplitude=float(fit.observed_motion_m_s.median())
    thresholds=ROOT/"regime.json"
    state=dict(observed_motion=amplitude,forcing_hz=freq,training_only=True)
    if thresholds.exists():
        from run_innovations import read_json
        assert read_json(thresholds)==state
    else:
        write(thresholds,state)
    records=[]
    for role,data in raw.items():
        metadata=known[role].assign(motion=lambda v:np.where(v.observed_motion_m_s.ge(amplitude),"motion_high","motion_low"),
                                    forcing=lambda v:np.where(v.frequency_hz.ge(freq),"frequency_high","frequency_low"))
        for view in ("full","common"):
            records.extend(frame_panel(data,role,metadata,view))
        print(role,len(metadata),"measured deformations",flush=True)
    ref=pd.DataFrame(r for r in records if r["kind"]=="reference")
    a=pd.DataFrame(r for r in records if r["kind"]=="oracle")
    a.to_csv(OUT/"windows.csv.gz",index=False,compression=GZIP)
    ref.to_csv(OUT/"references.csv.gz",index=False,compression=GZIP)
    strata=pd.concat([a.assign(condition="overall"),a.assign(condition=a.motion),a.assign(condition=a.forcing)],ignore_index=True)
    stats=paired(strata)
    stats.to_csv(OUT/"paired.csv",index=False)
    fields=[k for k in (*LIBRARY,"motion_fit_clock") if k in ref]
    references=pd.concat([ref.assign(condition="overall"),ref.assign(condition=ref.motion),ref.assign(condition=ref.forcing)],ignore_index=True)
    by_file=references.groupby(["role","view","condition","file"])[fields].mean()
    by_file.groupby(level=[0,1,2]).mean().to_csv(OUT/"regime_absolute.csv")
    write(OUT/"receipt.json",dict(code=sha_file(__file__),source=sha_file(ROOT/"data.json"),regime=sha_file(thresholds),
                                updates=0,new_native_denoises=0,oracle_point_fitted_or_deployed=False,
                                products={f.name:sha_file(f) for f in OUT.iterdir() if f.name!="receipt.json"}))
    print(stats.query("condition=='overall'")[["role","view","anchor","control","gain_pct","file_lo","file_hi","files"]]
          .to_string(index=False),flush=True)


if __name__=="__main__":
    main()
