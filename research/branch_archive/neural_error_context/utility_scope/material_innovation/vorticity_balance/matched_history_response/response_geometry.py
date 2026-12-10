"""Nested, rank-matched comparisons after observed-only historical responses."""
import pandas as pd
import torch

from acquire import fingerprint
from acquire_poitiers import sha_file, write
from condition_issue import RECEIPT as NATIVE_RECEIPT, load_tangents
from issue_history_response import RECEIPT, ROOT, load_responses
from load_signal import measured_fold, source_provenance
from native_opportunity import center, tiles
from ridge_data import FOLDS, fold_arrays
from sampling_context.score_context import boot, gain
from scale_screen import binding
from score_external import GZIP
from train_prefix import configure

OUT = ROOT / "geometry"
COMMON = ("upstream_difference", "proxy_difference")
BANKS = {
    "common": COMMON,
    "common_history": (*COMMON, "history_secant"),
    "common_native": (*COMMON, "native_tangent"),
    "common_native_history": (*COMMON, "history_secant", "native_tangent"),
    "common_history_twice": (*COMMON, "history_secant", "upstream_secant"),
    "history_native_point": (*COMMON, "history_secant", "native_point"),
    "point_then_tangent": (*COMMON, "history_secant", "native_point", "native_tangent"),
    "point_then_history": (*COMMON, "history_secant", "native_point", "upstream_secant"),
    "point_then_shifted": (*COMMON, "history_secant", "native_point", "mistimed_tangent"),
}
REFERENCES = (("common_history","common"),("common_native","common"),("common_native","common_history"),
              ("common_native_history","common_history"),("common_native_history","common_native"),
              ("common_history_twice","common_history"),("common_native_history","common_history_twice"),
              ("history_native_point","common_history"),
              ("point_then_tangent","history_native_point"),("point_then_history","history_native_point"),
              ("point_then_shifted","history_native_point"),("point_then_tangent","point_then_history"),
              ("point_then_tangent","point_then_shifted"))


def fields(batch, tangent, secant):
    a = batch.anchor
    raw = dict(upstream_difference=batch.upstream-a, proxy_difference=batch.strict-a,
               native_point=batch.native-a, native_tangent=tangent, mistimed_tangent=tangent.roll(4, dims=2),
               history_secant=secant["strong_history"], upstream_secant=secant["upstream_history"])
    assert all(u.shape == batch.target.shape and u.isfinite().all() for u in raw.values())
    return raw


def columns(v, dynamic):
    """One action per four physical leads, with equal supports across methods."""
    vector = tiles(v.double()).transpose(1, 2).unsqueeze(2)
    indicator = torch.eye(5, dtype=vector.dtype, device=vector.device).repeat_interleave(4, dim=1)
    values = vector * indicator[None, None, :, :, None]
    if dynamic:
        values = values-values.mean(3, keepdim=True)
    flat = values.flatten(3)
    return flat/flat.norm(dim=-1,keepdim=True).clamp_min(1e-10)


def exact(vectors, target, gram, dot, indices):
    active = torch.as_tensor(indices, device=dot.device)
    g = gram.index_select(-1,active).index_select(-2,active)
    s = dot.index_select(-1,active)
    eig, axes = torch.linalg.eigh(g)
    valid = eig > 1e-8 * eig[..., -1:].clamp_min(1e-12)
    inv = torch.where(valid, eig.clamp_min(1e-12).reciprocal(), torch.zeros_like(eig))
    alpha = (axes @ ((axes.transpose(-1,-2) @ s.unsqueeze(-1))*inv.unsqueeze(-1))).squeeze(-1)
    adjustment = alpha.unsqueeze(-2) @ vectors.index_select(-2,active)
    correction = adjustment.squeeze(-2).reshape(len(vectors),32,20,128)
    estimated = (target-correction).square().mean((1,3))
    assert (estimated.mean(1) <= target.square().mean((1,2,3)) + 1e-11).all()
    count = (2*alpha*s-(alpha*(g @ alpha.unsqueeze(-1)).squeeze(-1))).sum(-1).mean(-1)/target[0,0].numel()
    observed = (target.square().mean((1,2,3))-estimated.mean(1))
    assert torch.allclose(count, observed, rtol=1e-6, atol=1e-12)
    return estimated, valid.sum(-1).float().mean(-1)


@torch.no_grad()
def evaluate(batch, keys):
    raw, decomposition = [], []
    activity = (batch.observed[:,:,15:].diff(dim=2).square().mean((1,2,3,4))).sqrt()
    for mode in ("full","dynamic"):
        e=batch.target.double()-batch.anchor.double()
        if mode=="dynamic":
            e=center(e)
        target=tiles(e).transpose(1,2)
        d=torch.cat([columns(v,mode=="dynamic") for v in keys.values()], dim=2)
        order={k:list(range(i*5,(i+1)*5)) for i,k in enumerate(keys)}
        gram=d @ d.transpose(-1,-2)
        dot=(d @ target.flatten(2).unsqueeze(-1)).squeeze(-1)
        base=target.square().mean((1,3))
        metrics,ranks={},{}
        for arm,names in BANKS.items():
            indices=sum([order[k] for k in names],[])
            metrics[arm],ranks[arm]=exact(d,target,gram,dot,indices)
            scores=torch.stack((base,metrics[arm]),dim=2).cpu().tolist()
            for info,exposure,row,rank in zip(batch.rows,activity.tolist(),scores,ranks[arm].tolist()):
                identity={k:info[k] for k in ("file","origin","group","rate")}
                raw.extend(dict(mode=mode, arm=arm, **identity, lead=lead, base=v[0], mse=v[1],
                                observed_activity=exposure, mean_local_rank=rank) for lead,v in enumerate(row,1))
        s={arm:v.mean(1) for arm,v in metrics.items()}
        for nested, inner in (("common_native_history","common_history"),("common_native_history","common_native"),
                              ("point_then_tangent","history_native_point"),("point_then_history","history_native_point"),
                              ("point_then_shifted","history_native_point")):
            assert (s[nested] <= s[inner]+1e-10).all()
        shared=s["common"]-s["common_history"]-s["common_native"]+s["common_native_history"]
        unique_native=s["common_history"]-s["common_native_history"]
        unique_history=s["common_native"]-s["common_native_history"]
        assert torch.allclose(shared+unique_native+unique_history,s["common"]-s["common_native_history"],
                              atol=1e-12,rtol=0)
        dimensions=torch.stack((base.mean(1), s["common"], shared,unique_native,unique_history,
                                s["history_native_point"]-s["point_then_tangent"],
                                s["history_native_point"]-s["point_then_history"]),dim=1).cpu().tolist()
        names=("frozen","common","shared","conditional_native","conditional_history","post_point_tangent","post_point_history")
        for info,values in zip(batch.rows,dimensions):
            decomposition.append(dict(mode=mode,**{k:info[k] for k in ("file","origin","group","rate")},**dict(zip(names,values))))
    return raw,decomposition


def summary(raw):
    out=[]
    for (mode,rate),data in pd.concat((raw,raw.assign(rate=0))).groupby(["mode","rate"]):
        for segment,frame in (("all",data),("first",data[data.lead.eq(1)]),
                              ("early5",data[data.lead.le(5)]),("late5",data[data.lead.ge(16)])):
            grouped = frame.groupby(["group","file","arm"]).mse.mean().unstack()
            grouped["frozen"] = frame.groupby(["group","file"]).base.mean()
            assert len(grouped)==16
            for candidate,reference in (*REFERENCES, *((arm,"frozen") for arm in BANKS)):
                out.append(dict(mode=mode,rate=rate,segment=segment,arm=candidate,reference=reference,
                                **boot(grouped[[candidate,reference]],gain)))
    return pd.DataFrame(out)


def main():
    configure()
    torch.set_num_threads(4)
    OUT.mkdir(exist_ok=True)
    blob,y,previous=binding()
    s=load_responses()
    b=load_tangents()
    assert s["rows"]==b["rows"]==blob["rows"] and s["observations"]==b["observations"]
    assert [fingerprint(x) for x in blob["x"]]==s["observations"]
    rows,decomposition=[],[]
    for fold,group in enumerate(FOLDS):
        _, ids=fold_arrays(blob["rows"],group)
        pack=measured_fold(blob,y,previous,fold,42,True,"held")
        for j in range(0,len(ids),4):
            i=list(range(j,min(j+4,len(ids))))
            x=[ids[k] for k in i]
            part=type(pack)([pack.rows[k] for k in i],pack.observed[i],pack.native[i],pack.upstream[i],pack.strict[i],
                            pack.anchor[i],pack.target[i],pack.mask[i],{k:v[i] for k,v in pack.competitors.items()})
            f=fields(part,b["fields"]["aligned"][x].cuda(),{name:s[name][x].cuda() for name in ("strong_history","upstream_history")})
            a,c=evaluate(part,f)
            rows.extend(a)
            decomposition.extend(c)
        print("fold",fold,"scored",flush=True)
    all_leads=pd.DataFrame(rows)
    assert len(all_leads)==64*20*2*len(BANKS)
    assert not all_leads.duplicated(["mode","arm","file","origin","rate","lead"]).any()
    all_leads.to_csv(OUT/"physical_leads.csv.gz",index=False,compression=GZIP)
    pd.DataFrame(decomposition).to_csv(OUT/"commonality.csv",index=False)
    result=summary(all_leads)
    result.to_csv(OUT/"paired.csv",index=False)
    write(OUT/"receipt.json",dict(code=sha_file(__file__),history_issue=sha_file(RECEIPT),native_issue=sha_file(NATIVE_RECEIPT),
          history=source_provenance(),basis=BANKS,rows=len(all_leads),windows=len(decomposition),targets_used=True,
          new_native_denoises=0, products={p.name:sha_file(p) for p in OUT.glob("*.csv*")}))
    print(result.query("rate==0 and segment=='all' and reference!='frozen'")
          [["mode","arm","reference","effect_pct","file_lo","file_hi"]].to_string(index=False),flush=True)


if __name__=="__main__":
    main()
