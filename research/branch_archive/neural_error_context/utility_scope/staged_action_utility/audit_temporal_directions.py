"""Measure out-of-span directional opportunity with frozen legal forecast derivatives."""

from pathlib import Path

import numpy as np
import pandas as pd
import torch

from dense_hindcast import support_error
from direction_data import physical
from episode_data import Support
from fit_dynamic import setup
from fit_local_transition import projection
from fit_phase import GZIP, save, trusted
from fit_shear_transfer import banks
from history_basis import XOnlyCenter
from infer_staged_phase import pack as staged_pack, read
from kinematics_data import digest
from replay_opened_geometries import verified
from revision_data import Context

from build_action_folds import HERE, OUT as ACTIONS

OUT = HERE/"direction_audit"
DIMS = (1,2,3,4)
SCALES = (("all",0,19),("early",0,4),("middle",4,14),("late",14,19))


def project_off(x, v):
    u = v/v.square().mean(DIMS,keepdim=True).clamp_min(1e-25).sqrt()
    return x-(x*u).mean(DIMS,keepdim=True)*u


def rms_match(x, ref):
    a,b=(z.norm(dim=1,keepdim=True) for z in (x,ref))
    return torch.where(a>1e-12,x*b/a.clamp_min(1e-12),-ref)


def temporal(x, final_observed):
    step=x.diff(dim=2)
    extended=torch.cat((final_observed[:,:,None],x),2)
    curvature=extended.diff(dim=2).diff(dim=2)
    return step,curvature


def amount(v,e):
    dot=(v*e).mean(DIMS)
    energy=v.square().mean(DIMS).clamp_min(1e-25)
    return (dot.square()/energy).cpu().numpy(),dot.cpu().numpy(),energy.cpu().numpy()


@torch.inference_mode()
def terms(rows, fields, forecast, difference, q, name):
    b,k,e,unit,existing=(z.double().cuda() for z in (
        fields["native"],fields["strict_history"],(fields["y"]-forecast)[:,:,1:],difference[:,:,1:],q[:,:,1:]))
    base=forecast.double().cuda()
    first=fields["x"][:,:,-1].double().cuda()
    target=fields["y"].double().cuda()-base
    reference=target.square().mean(DIMS).cpu().numpy()
    raw=temporal(b,first)
    base_axis=temporal(base,first)
    h_axis=temporal(k,first)
    proposals = {
        "native_ordered":raw,
        "native_reversed":tuple(rms_match(x.flip((2,)),x) for x in raw),
        "strong_history":tuple(rms_match(x,r) for x,r in zip(h_axis,raw)),
        "issued_point":tuple(rms_match(x,r) for x,r in zip(base_axis,raw)),
    }
    actual=amount(existing,e)
    before=(2*(e*existing).mean(DIMS)-existing.square().mean(DIMS)).cpu().numpy()
    records=[]
    keys=["domain","panel","file","rate","input_sha256"]
    for which,(lo,hi) in ((a,(b,c)) for a,b,c in SCALES):
        for label,(x,y) in proposals.items():
            # The band selects raw directions only. Both directions must
            # return to the same valid whole-window subspace before scoring.
            parts=[]
            for item in (x,y):
                cut=torch.zeros_like(item)
                cut[:,:,lo:hi]=item[:,:,lo:hi]
                parts.append(project_off(projection(cut,unit),existing))
            lead,second=parts
            second=project_off(second,lead)
            one,a,energy=amount(lead,e)
            two,b,energy2=amount(second,e)
            projection_norm=(lead*existing).mean(DIMS).abs().max().item()
            assert projection_norm<1e-8
            if which=="all":
                assert np.max(one+two-reference)<2e-6
            records.append(rows[keys].assign(scope=name,band=which,arm=label,base=reference,
                                            one_direction=one/20*19,new_span=(one+two)/20*19,
                                            current_span=actual[0]/20*19,current_gain=before/20*19,
                                            native_direction_alignment=a,lead_direction_energy=energy,second_energy=energy2))
    return pd.concat(records,ignore_index=True)


def on_source():
    _,rows,fields,_,_,_,identity=banks()
    output=[]
    hashes=rows.set_index("input_sha256")
    trusted(ACTIONS,"moments.csv.gz")
    for i in range(3):
        folder=ACTIONS/str(i)
        trusted(folder,"physical_fields.pt")
        x=torch.load(folder/"physical_fields.pt",map_location="cpu",weights_only=True)
        hashed=x["input_sha256"]
        ids=rows.reset_index().set_index("input_sha256")["index"].loc[hashed].to_numpy()
        m=hashes.loc[hashed].reset_index()
        for group in np.array_split(np.arange(len(ids)),(len(ids)+31)//32):
            s={k:fields[k][ids[group]] for k in ("native","strict_history","x","y")}
            output.append(terms(m.iloc[group],s,x["base"][group],x["difference"][group],x["action"][group],"source_oof"))
    return pd.concat(output,ignore_index=True),identity


@torch.inference_mode()
def on_opened():
    rows,cache,omitted,stamp=verified()
    assert not omitted
    context,history,help_=Context(),XOnlyCenter(),Support()
    out=[]
    for domain,m in rows.groupby("domain"):
        r=m.assign(panel=domain)
        obs={k:v[m.index.to_numpy()] for k,v in cache.items()}
        fields=dict(native=obs["b"],simple_refit=obs["simple"],x=obs["x"])
        s,h,e=[],[],[]
        for x,b,v in zip(obs["x"].split(6),obs["b"].split(6),obs["v"].split(6)):
            x=x.cuda()
            _,refs=context(x,b.cuda(),v.cuda(),benchmarks=True)
            s.append(refs["ordinary_ridge"].cpu())
            h.append(physical(history(x)[0]).cpu())
            e.append(support_error(x,help_).cpu())
        fields.update(ordinary_ridge=torch.cat(s),strict_history=torch.cat(h),error=torch.cat(e))
        p=staged_pack(r,fields)
        reread=read(p,42,("ordered_lag1",))["ordered_lag1"]["forecast"]
        base,delta=p.anchor.cpu(),p.raw_difference.cpu()
        current=reread-base
        fields["y"]=obs["y"]
        for batch in np.array_split(np.arange(len(r)),(len(r)+27)//28):
            x={k:fields[k][batch] for k in ("native","strict_history","x","y")}
            out.append(terms(r.iloc[batch],x,base[batch],delta[batch],current[batch],"opened_replication"))
        print(domain,len(r),"frozen-window directions",flush=True)
    return pd.concat(out,ignore_index=True),stamp


def score(x):
    groups=["scope","domain","panel","band","arm"]
    meters=["base","one_direction","new_span","current_span","current_gain","native_direction_alignment"]
    by_file=x.groupby([*groups,"file"])[meters].mean()
    by_file.to_csv(OUT/"files.csv.gz",compression=GZIP)
    wide=by_file.groupby(level=groups).mean()
    for concept in meters[1:-1]:
        wide[concept+"_pct"]=100*wide[concept]/wide.base
    wide.reset_index().to_csv(OUT/"summary.csv",index=False)
    cols=["scope","domain","panel","band","arm","current_span_pct","new_span_pct"]
    print(wide.reset_index().query('band=="all" and arm in ["native_ordered","native_reversed","strong_history","issued_point"]')[
        cols].round(4).to_string(index=False),flush=True)


if __name__=="__main__":
    setup()
    OUT.mkdir(exist_ok=True)
    a,source=on_source()
    b,opened=on_opened()
    final=pd.concat((a,b),ignore_index=True)
    assert np.isfinite(final.select_dtypes("number").to_numpy()).all()
    final.to_csv(OUT/"window_terms.csv.gz",index=False,compression=GZIP)
    score(final)
    save(OUT,code=digest(Path(__file__)),protocol=digest(HERE/"DIRECTION_PROTOCOL.md"),fit=digest(ACTIONS/"receipt.json"),
         source=source,opened=opened,truth_coefficient_only=True,updates=0,new_native_denoises=0,new_confirmation_opened=0)
