"""Issue and score low-rank signed displacement probes on measured velocity windows."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from calibration_data import held_archive, held_fold, source, source_fold
from fit_dynamic import setup
from fit_mixed_piv import base_meta
from fit_phase import GZIP, output_rows, save, trusted
from piv_bridge import SPLITS, common, loaded_bridge
from refinement_net import build
from ridge_field_refinement import OUT as RIDGE, choose, forecast, moments
from stage_refinement_fields import HERE as PRIOR, SEEDS, filestamp, trusted_bank

from phase_basis import (
    ARMS, MODES, basis, coordinates, descriptors, infer, limit,
    oracle, reconstruct, rms, tune,
)

HERE = Path(__file__).resolve().parent
OUT = HERE/"results"
BASES = ("fixed_half","two_band_scale","outside_scalar")
PAIRED = ("shifted_matched","unsigned_matched")


def locked(seed,j):
    adj = PRIOR/"scale_diagnostic"/str(seed)/str(j)
    fit = RIDGE/str(seed)/str(j)
    rec = trusted(adj,"source_group_oof.csv")
    trusted(fit,"fit.pt")
    q = rec["scale_coefficients"]
    path = fit/"fit.pt"
    weights = torch.load(path,map_location="cpu",weights_only=True)["coefficient"].cuda()
    initial = PRIOR.parent/"observed_action_axis"/"results"/str(seed)/str(j)
    scalar = trusted(initial,"crossfit_moments.csv")["calibration"]["scalar"]
    return weights, (q["early"],q["late"]), [v[0] for v in scalar], {
        "ridge":filestamp(path),"scale":filestamp(adj/"receipt.json"),
        "scalar":filestamp(initial/"receipt.json"),
    }


def calibrated(delta,factors):
    return delta*delta.new_tensor([factors[0]]*5+[factors[1]]*15).view(1,1,20,1,1)


def inputs(pack,x,native,delta,factor,scalar,units):
    from refinement_net import project

    fixed, difference = pack.mean/units,pack.difference/units
    raw = delta/units
    phase = dict(aligned=fixed,shifted=fixed,history=x/units,native=native/units-fixed)
    along = project(raw,difference)
    two = fixed+calibrated(raw,factor)
    refs = dict(fixed_half=fixed,two_band_scale=two,
                outside_scalar=fixed+calibrated(along,factor)+calibrated(raw-along,scalar))
    return phase, difference,raw,refs


@torch.inference_mode()
def fit_probes(seed,j,source_bank, factor,scalar):
    rows,p,y,ids = source_fold(j,seed)
    raw = source_bank["raw"]
    z = moments(p,y,rows)
    delta = torch.empty_like(p.mean)
    for g,m in rows.groupby("group"):
        other = {file:v for file,v in z.items() if v["group"]!=g}
        w,penalty,_ = choose(other)
        i = m.index.to_numpy()
        delta[i] = forecast(p,w)[i]-p.mean[i]
    x,native = (raw[v][ids].cuda() for v in ("x","native"))
    phase, d, ridge,refs = inputs(p,x,native,delta,factor,scalar,1.)
    scale = p.scale.flatten()[:,None,None]
    e = y-refs["two_band_scale"]
    heads,logs = {},[]
    for mode in MODES:
        bank = basis(phase[mode],d,ridge,mode)
        y_coord = coordinates(bank,e)/scale
        for name,(key,kind) in ARMS.items():
            if mode!=key:
                continue
            model,pen,trial = tune(descriptors(p,kind),y_coord,scale,rows)
            heads[name] = {k:v.cpu() for k,v in model.items()}
            logs.extend(dict(arm=name,held_inner_group=g,penalty=lam,held_risk=mse,chosen=lam==pen)
                        for g,lam,mse in trial)
    return heads,pd.DataFrame(logs),rows


@torch.inference_mode()
def point(pack,x,native,delta,factor,scalar,heads,units=1.,diagnostic=None):
    phase, d, ridge,refs = inputs(pack,x,native,delta,factor,scalar,units)
    base = refs["two_band_scale"]
    scale = pack.scale.flatten()[:,None,None]/units
    budget = rms(ridge)
    fields,coefs,side = dict(refs),{},{}
    for mode in MODES:
        z = basis(phase[mode],d,ridge,mode)
        side[mode] = diagnostic(z,budget) if diagnostic else None
        for name,(key,kind) in ARMS.items():
            if mode!=key:
                continue
            model = {k:v.to(x.device) for k,v in heads[name].items()}
            a = limit(infer(descriptors(pack,kind),model)*scale,budget)
            fields[name] = base+reconstruct(z,a,base)
            coefs[name] = a
        others = {"aligned":("phase_unsigned","unsigned_matched"),"shifted":("shifted_signed","shifted_matched")}
        if mode in others:
            name,matched = others[mode]
            a = coefs[name]
            ref = coefs["phase_signed"].norm(dim=-1)
            norm = a.norm(dim=-1)
            if (norm<1e-14).any():
                a = torch.where(norm.unsqueeze(-1)<1e-14,coefs["phase_signed"],a)
                norm = a.norm(dim=-1)
            a = a*(ref/norm.clamp_min(1e-14)).unsqueeze(-1)
            decoded = reconstruct(z,a,base)
            desired = rms(fields["phase_signed"]-base)
            norm_decoded = rms(decoded)
            decoded = decoded * (desired/norm_decoded.clamp_min(1e-14))[:,None,:,None,None]
            fields[matched] = base+decoded
            torch.testing.assert_close(rms(fields[matched]-base),rms(fields["phase_signed"]-base),
                                       rtol=2e-4,atol=3e-8)
    return {k:v.cpu() for k,v in fields.items()},side


def save_diagnostic(y, model, meta, seed, mask=None):
    error = y-model["two_band_scale"]
    weight = mask[:,None] if mask is not None else torch.ones_like(y[:,:1],dtype=torch.bool)
    den = 2*weight.sum((1,3,4))
    tbl = []
    for k,p in model.items():
        if k in BASES:
            continue
        v = p-model["two_band_scale"]
        energy = (v.square()*weight).sum((1,3,4))/den
        alignment = (v*error*weight).sum((1,3,4))/den
        f = meta.loc[meta.index.repeat(20)].reset_index(drop=True).copy()
        tbl.append(f.assign(arm=k,seed=seed,lead=np.tile(np.arange(1,21),len(y)),
                            energy=energy.flatten().numpy(),alignment=alignment.flatten().numpy(),
                            net=(2*alignment-energy).flatten().numpy()))
    return pd.concat(tbl,ignore_index=True)


def oracle_rows(target,seed,scenario,meta,energy):
    f = meta.loc[meta.index.repeat(20)].reset_index(drop=True)
    return f.assign(seed=seed,basis=scenario,lead=np.tile(np.arange(1,21),len(meta)),
                    improvement=energy.flatten().numpy(),base_mse=target.flatten().numpy())


@torch.inference_mode()
def fit_and_issue():
    from dataset_v5 import LOCAL

    setup()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.set_num_threads(4)
    source_bank,_,_ = source()
    held = held_archive()
    old, old_info = trusted_bank("poitiers_inputs")
    previous, previous_note = trusted_bank("poitiers_predictions")
    assert previous["rows"]==old["rows"] and not previous_note["read_future"]
    proportion = old_info["scale"]
    rate = np.full(len(old["rows"]),2)
    raw = common(pd.DataFrame(dict(rate=rate)),old["raw"])
    restored = OUT/"poitiers"
    archive_predictions = {}
    archives = LOCAL/"fixed_blend_residual"
    for seed in SEEDS:
        for j in range(4):
            root = OUT/str(seed)/str(j)
            root.mkdir(exist_ok=True,parents=True)
            w,factor,scalar,identity = locked(seed,j)
            model, cv, source_rows = fit_probes(seed,j,source_bank,factor,scalar)
            torch.save(model,root/"fit.pt")
            cv.to_csv(root/"cv.csv",index=False)
            scope, rows, pack, y, refs = held_fold(j,seed,held)
            y = y.cpu()
            meta,*_ = loaded_bridge(j)
            ids = np.flatnonzero(meta.panel.eq(scope)&meta.group.isin(SPLITS[j]))
            assert base_meta(meta.iloc[ids]).input_sha256.tolist()==rows.input_sha256.tolist()
            x = held[2]["x"][ids].cuda()
            n = refs["native"].cuda()
            delta = forecast(pack,w)-pack.mean
            anchor = pack.mean+calibrated(delta,factor)
            target = y.cuda()-anchor
            physical, diagnostic = point(pack,x,n,delta,factor,scalar,model,diagnostic=lambda z,b:oracle(z,target,b).cpu())
            check = pd.read_csv(PRIOR/"scale_diagnostic"/str(seed)/str(j)/"physical_leads.csv.gz").query('arm=="two_band_scale"')
            past = PRIOR.parent/"observed_action_axis"/"results"/str(seed)/str(j)/"held_leads.csv.gz"
            outside = pd.read_csv(past).query('arm=="outside_scalar"')
            fields = []
            for arm, p in physical.items():
                output_rows(fields,rows,arm,144,seed,p,y,physical["two_band_scale"])
            scores = pd.DataFrame(fields)
            for name,ref in (("two_band_scale",check),("outside_scalar",outside)):
                keys = ["input_sha256","file","lead"]
                paired = scores[scores.arm.eq(name)].merge(ref,on=keys,suffixes=("","_old"),validate="one_to_one")
                assert len(paired)==len(rows)*20
                np.testing.assert_allclose(paired.mse,paired.mse_old,rtol=7e-6,atol=2e-9)
            scores.to_csv(root/"held_leads.csv.gz",index=False,compression=GZIP)
            m = rows[["file","group","origin","rate","input_sha256"]]
            save_diagnostic(y,physical,m,seed).to_csv(root/"held_action.csv.gz",index=False,compression=GZIP)
            e = target.square().mean((1,3,4)).cpu()
            pd.concat([oracle_rows(e,seed,a,m,b) for a,b in diagnostic.items()]).to_csv(
                root/"held_oracle.csv.gz",index=False,compression=GZIP)
            if j==3:
                k=str(seed)
                p=build(raw["x"],raw["signed"],rate,raw["native"],old["specialist"][k]*proportion,old["additive"][k]*proportion)
                prior=(previous["fields"][f"{seed}/matched_ridge"].cuda()*proportion-p.mean)
                fields,_=point(p,raw["x"].cuda(),raw["native"].cuda(),prior,factor,scalar,model,units=proportion)
                torch.testing.assert_close(fields["two_band_scale"],previous["fields"][f"{seed}/two_band_scale"],rtol=7e-6,atol=2e-7)
                phase,d,r,ref = inputs(p,raw["x"].cuda(),raw["native"].cuda(),prior,factor,scalar,proportion)
                archive_predictions[k] = dict(fields=fields,phase={a:v.cpu() for a,v in phase.items()},
                                                difference=d.cpu(),ridge=r.cpu())
            save(root,seed=seed,fold=j,scope=scope,source_windows=len(source_rows),held_windows=len(rows),
                 source_files=sorted(source_rows.file.unique().tolist()),excluded_groups=sorted(map(int,SPLITS[j])),
                 source_cache=filestamp(PRIOR/"source"/"target_disjoint.json"),baseline=identity,
                 code=filestamp(__file__),basis_code=filestamp(HERE/"phase_basis.py"),
                 new_native_denoises=0,new_confirmation_opened=0)
            print(seed,j,scope,len(rows),"windows scored",flush=True)
    restored.mkdir(exist_ok=True,parents=True)
    dest = archives/"fixed_phase_tangents_poitiers.pt"
    tmp = dest.with_suffix(".part")
    torch.save(archive_predictions,tmp)
    tmp.replace(dest)
    save(restored,bank=dest.name,bank_sha256=filestamp(dest),target_opened=False,
         registered_input=filestamp(PRIOR/"source"/"poitiers_inputs.json"),
         fit_receipts={str(s):filestamp(OUT/str(s)/"3"/"receipt.json") for s in SEEDS},
         new_native_denoises=0,new_confirmation_opened=0)


@torch.inference_mode()
def poitiers():
    from dataset_v5 import LOCAL
    from poitiers_refinement import old_data
    from score_external import measurements

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.set_num_threads(4)
    loc = OUT/"poitiers"
    lock = json.loads((loc/"receipt.json").read_text())
    p = LOCAL/"fixed_blend_residual"/lock["bank"]
    assert filestamp(p)==lock["bank_sha256"] and not lock["target_opened"]
    a = torch.load(p,map_location="cpu",weights_only=True)
    old,truth_hash,truth=old_data(True)
    mask,y = truth["mask"],truth["y"]
    m = pd.DataFrame(old["rows"])[["file","group","origin"]].assign(rate=2)
    scores, actions, oracle_values = [],[],[]
    for k, v in a.items():
        s=int(k)
        for arm,val in v["fields"].items():
            scores.extend(measurements(old["rows"],arm,s,val,y,mask))
        actions.append(save_diagnostic(y,v["fields"],m,s,mask))
        residual = (y-v["fields"]["two_band_scale"]).cuda()
        e = ((residual.cpu().square()*mask[:,None]).sum((1,3,4))/(2*mask.sum((2,3))))
        d,raw = v["difference"].cuda(),v["ridge"].cuda()
        for mode,p in v["phase"].items():
            b = basis(p.cuda(),d,raw,mode)
            g = oracle(b,residual,rms(raw),mask.cuda()).cpu()
            oracle_values.append(oracle_rows(e,s,mode,m,g))
    pd.DataFrame(scores).to_csv(loc/"held_leads.csv.gz",index=False,compression=GZIP)
    pd.concat(actions,ignore_index=True).to_csv(loc/"held_action.csv.gz",index=False,compression=GZIP)
    pd.concat(oracle_values,ignore_index=True).to_csv(loc/"held_oracle.csv.gz",index=False,compression=GZIP)
    dest = loc/"score"
    dest.mkdir(exist_ok=True)
    save(dest,locked_issue=filestamp(loc/"receipt.json"),truth=truth_hash,
         tables={k:filestamp(loc/k) for k in ("held_leads.csv.gz","held_action.csv.gz","held_oracle.csv.gz")},
         new_native_denoises=0,new_confirmation_opened=0)
    print("Old Poitiers masks scored after locked issuance",flush=True)


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase",choices=("issue","poitiers"))
    (fit_and_issue if p.parse_args().phase=="issue" else poitiers)()
