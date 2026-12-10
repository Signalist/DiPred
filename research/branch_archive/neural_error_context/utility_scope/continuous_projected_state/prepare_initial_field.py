"""Build genuinely out-of-original first-error estimates and a transport comparator."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from audit_coverage import write
from block_data import assemble
from build_relative_source import OUT as FOLDS,fold_draws
from fit_continuous import HERE
from fit_dynamic import setup
from fit_phase import GZIP,output_rows,points,save,trusted
from fit_shear_transfer import OUT as SCHEDULE
from kinematics_data import digest
from probe_observability import OUT as FIRST,Spatial,features,optimize,score
from replay_slow_anchor import OUT as ADAPTIVE
from score_phase import pairs

OUT = HERE/"initial_field"
ARM = "motion"


def sibling_reference():
    trusted(ADAPTIVE,"selector_physical_leads.csv.gz")
    q = pd.read_csv(ADAPTIVE/"selector_physical_leads.csv.gz",low_memory=False)
    return q.groupby("input_sha256").mse.mean()


@torch.no_grad()
def whole_selector(rows,b,ends,alpha,anchor):
    from continuous_head import legal_selector
    return legal_selector(rows,b,ends,anchor)[0].cpu()


def model_from(folder,width):
    trusted(folder,"step480.pt")
    m = Spatial(width).cuda().eval()
    m.load_state_dict(torch.load(folder/"step480.pt",map_location="cpu",weights_only=True))
    return m


def crossfit(rows,fields,points,alpha,anchor,identity):
    trust = trusted(FOLDS,"folds.csv.gz")
    fold_rows = pd.read_csv(FOLDS/"folds.csv.gz")
    assert fold_rows.input_sha256.tolist()==rows.input_sha256.tolist()
    assert fold_rows.target_sha256.tolist()==rows.target_sha256.tolist()
    fold = fold_rows.fold.to_numpy()
    archive = SCHEDULE/"42"
    trusted(archive,"draws.csv.gz")
    schedule = pd.read_csv(archive/"draws.csv.gz").source_index.to_numpy().reshape(-1,8)
    x,scale,refs = features(rows,fields,points,alpha,anchor)
    truth = (fields["y"][:,:,0]-refs["frozen_selector"]).cuda()
    selected = torch.empty_like(refs["frozen_selector"])
    identities,draws = {},[]
    tally = rows.assign(risk=truth.square().mean((1,2,3)).cpu().numpy())
    for k in range(3):
        held = np.flatnonzero(fold==k)
        train = tally[fold!=k]
        scales = train.groupby(["domain","file"]).risk.mean().groupby(level=0).mean().to_dict()
        w = truth.new_tensor(rows.domain.map(scales).to_numpy())
        draw = fold_draws(rows,schedule,fold,k)
        assert not (fold[draw]==k).any()
        q = OUT/str(k)
        q.mkdir(exist_ok=True)
        definition = q/"definition.json"
        write(definition,dict(code=digest(Path(__file__)),protocol=digest(HERE/"INITIAL_FIELD_NEXT.md"),data=identity,
                              fold=k,folds=trust["products"]["folds.csv.gz"],loss_scale=scales,arm=ARM,
                              draw_digest=__import__("hashlib").sha256(draw.tobytes()).hexdigest()))
        optimize(q/ARM,x[ARM],scale,truth,w,draw,42,ARM,digest(definition))
        net = model_from(q/ARM,x[ARM].shape[1])
        selected[held] = score(net,x[ARM][held],scale[held])
        identities[k] = digest(q/ARM/"receipt.json")
        draws.append(pd.DataFrame(dict(fold=k,step=np.repeat(np.arange(1,len(draw)+1),8),source_index=draw.flatten())))
        print("fold",k,len(held),"first fields",flush=True)
    pd.concat(draws,ignore_index=True).to_csv(OUT/"draws.csv.gz",index=False,compression=GZIP)
    return fold,selected,identities


def moments(rows,e,d,fold=None):
    y = e
    energy = d.square().mean((1,2,3)).numpy()
    xy = (y*d[:,:,None]).mean((1,3,4)).numpy()
    keys = ["domain","panel","file","origin","member","input_sha256"]
    meta = rows[keys]
    if fold is not None:
        meta = meta.assign(fold=fold)
    return pd.concat([meta.assign(lead=t+1,energy=energy,dot=xy[:,t]) for t in range(20)],ignore_index=True)


def profile(info):
    same_file = info.groupby(["domain","lead","file"])[["energy","dot"]].mean()
    same_domain = same_file.groupby(level=["domain","lead"]).mean()
    v = same_domain.groupby(level="lead").mean()
    assert v.index.tolist()==list(range(1,21)) and v.energy.gt(0).all()
    return (v.dot if isinstance(v.dot,pd.Series) else v["dot"])/v.energy


def evaluate(source_moments,held,first,alpha,anchor):
    net = None
    saved = []
    coefficients = profile(source_moments)
    pd.DataFrame(dict(lead=coefficients.index,coefficient=coefficients.to_numpy())).to_csv(OUT/"scalar_profile.csv",index=False)
    rows_out = []
    early_ref = sibling_reference()
    for r,b,pts in held:
        x,w,refs = features(r,b,pts,alpha,anchor)
        if net is None:
            net = model_from(first,x[ARM].shape[1])
        early = score(net,x[ARM],w)
        base = whole_selector(r,b,pts,alpha,anchor)
        baseline = (base-b["y"]).square().mean((1,2,3,4)).numpy()
        np.testing.assert_allclose(baseline,early_ref.loc[r.input_sha256],rtol=3e-5,atol=2e-8)
        coeff = torch.tensor(coefficients.to_numpy(),dtype=base.dtype)[None,None,:,None,None]
        final = base+coeff*early[:,:,None]
        joint = {"signed_selector":base,"early_axis_scalar":final,"strict_history":b["strict_history"],
                 "native_endpoint":pts[1],"history_endpoint":pts[0]}
        for name,z in joint.items():
            output_rows(rows_out,r,name,0,42,z,b["y"],base)
        saved.append((r.input_sha256.tolist(),early))
    lead = pd.DataFrame(rows_out)
    lead.to_csv(OUT/"physical_leads.csv.gz",index=False,compression=GZIP)
    f = points(lead)
    axes = ["domain","panel","file","arm"]
    report = []
    metrics = ["mse","first","early5","late5","dynamic","lag1","lag4"]
    q = f.groupby(axes)[metrics].mean()
    rng = np.random.default_rng(66900)
    for t,g in q.groupby(level=axes[:2]):
        wide = g.droplevel(axes[:2]).swaplevel().sort_index()
        for ref in ("signed_selector","strict_history","native_endpoint","history_endpoint"):
            for m in metrics:
                result = pairs(wide.loc["early_axis_scalar"],wide.loc[ref],m,rng)
                if result:
                    report.append(dict(zip(axes[:2],t),reference=ref,metric=m,**result))
    df = pd.DataFrame(report)
    df.to_csv(OUT/"paired.csv",index=False)
    print(df.query('domain!="source" and reference=="signed_selector" and metric in ("mse","first","late5")')[
          ["domain","panel","metric","effect_pct","group_lo","group_hi"]].round(4).to_string(index=False))
    return saved


def run():
    OUT.mkdir(exist_ok=True)
    (r,b,p),held,alpha,_,identity = assemble()
    archive = SCHEDULE/"42"
    anchor = json.loads((archive/"definition.json").read_text())["anchor"]
    fold,estimate,ids = crossfit(r,b,p,alpha,anchor,identity)
    e = b["y"]-whole_selector(r,b,p,alpha,anchor)
    info = moments(r,e,estimate,fold)
    info.to_csv(OUT/"source_moments.csv.gz",index=False,compression=GZIP)
    incumbent = FIRST/"42"/ARM
    held_fields = evaluate(info,held,incumbent,alpha,anchor)
    torch.save(dict(source_input_sha256=r.input_sha256.tolist(),source_estimate=estimate,held=held_fields),OUT/"fields.pt")
    save(OUT,code=digest(Path(__file__)),data=identity,source_fits=ids,issued_first_head=digest(incumbent/"receipt.json"),
         weights_fit_on_source_only=True,scalar_transport_comparator_only=True,updates=1440,
         new_native_denoises=0,new_confirmation_opened=0)


if __name__=="__main__":
    setup()
    run()
