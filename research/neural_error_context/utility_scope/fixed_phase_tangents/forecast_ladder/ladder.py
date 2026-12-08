"""Issue matched phase actions and decompose their physical forecasting utility."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from calibration_data import held_archive, held_fold
from differential_data import Support
from fit_dynamic import setup
from fit_mixed_piv import base_meta
from fit_phase import GZIP, save, trusted
from phase_basis import rms
from phase_state import support_response, tangents
from piv_bridge import SPLITS, common, loaded_bridge
from ridge_field_refinement import forecast
from run_phase import inputs, locked, SEEDS
from stage_refinement_fields import filestamp, trusted_bank
from transfer_bridge import OUT as BRIDGE

HERE = Path(__file__).resolve().parent
OUT = HERE / "results"
CENTERS = ("native", "simple", "direct", "history", "blend", "calibrated")
PAIRS = (
    ("native", "simple"),
    ("native", "direct"),
    ("native", "blend"),
    ("history", "blend"),
    ("direct", "blend"),
    ("blend", "calibrated"),
)
DIMS = (1, 3, 4)


def pairs_terms(projected, first, second):
    """Remove the two pre-issued directions with per-lead Gram-Schmidt."""
    d0 = first / rms(first).clamp_min(1e-14)[:, None, :, None, None]
    second = second - (second*d0).mean(DIMS, keepdim=True)*d0
    d1 = second / rms(second).clamp_min(1e-14)[:, None, :, None, None]
    u = projected - (projected*d0).mean(DIMS, keepdim=True)*d0
    return u - (u*d1).mean(DIMS, keepdim=True)*d1


def direction(p, s):
    z = p - p.mean(2, keepdim=True)
    return (tangents(z)*s[:, :, None, None, None, None]).sum(1)


def energy_match(proposal, cap):
    n = rms(proposal)
    return proposal*(cap/n.clamp_min(1e-14))[:, None, :, None, None]


@torch.inference_mode()
def actions(x, points, raw, helper, factors):
    observed = support_response(x, helper)
    s = 4*observed["signed_state"][:, :, :8].mean(1)
    t = 4*observed["shifted_state"][:, :, :8].mean(1)
    raw_dir = {k: direction(points[k], s) for k in CENTERS}
    shifted = {k: direction(points[k], t) for k in CENTERS}
    cap = torch.minimum(rms(raw_dir["calibrated"])*factors["future/signed"], rms(raw))
    norms = torch.stack([rms(v) for v in (*raw_dir.values(), *shifted.values())])
    valid = norms.min(0).values > 1e-12
    budget = torch.where(valid, cap, 0)
    signed_pack = {k:energy_match(v,budget) for k,v in raw_dir.items()}
    shifted_pack = {k:energy_match(v,budget) for k,v in shifted.items()}
    for v in (*signed_pack.values(), *shifted_pack.values()):
        torch.testing.assert_close(rms(v),budget,rtol=8e-6,atol=3e-9)
    first = points["blend"]-points["native"]
    second = points["calibrated"]-points["blend"]
    rem = pairs_terms(raw_dir["calibrated"],first,second)
    ortho = energy_match(rem,torch.where(rms(rem)>1e-12,budget,0))
    for a in (first,second):
        err=(ortho*a).mean(DIMS).abs()
        assert float(err.max()) < 5e-9
    return dict(base={k:v.cpu() for k,v in points.items()},
                signed={k:v.cpu() for k,v in signed_pack.items()},
                shifted={k:v.cpu() for k,v in shifted_pack.items()},
                ortho=ortho.cpu(), budget=budget.cpu(), invalid_leads=int((~valid).sum()))


def dot(a,b,mask,area):
    return ((a*b)*mask).mean(DIMS)/area


def array(meta,n):
    return meta.loc[meta.index.repeat(n)].reset_index(drop=True).assign(lead=np.tile(np.arange(1,n+1),len(meta)))


def append(meta,mapping,**keys):
    return meta.assign(**keys,**{k:v.reshape(-1).numpy() for k,v in mapping.items()})


def checked_score(packet, y, meta, seed, scope, visible=None):
    """Point and oracle scoring with real mask and full-grid deployment budget."""
    mask=torch.ones_like(y[:, :1]) if visible is None else visible[:, None].to(y)
    area=mask.mean(DIMS)
    assert area.min()>0
    lead_meta=array(meta,y.shape[2])
    output=[]
    base=packet["base"]
    s,t=packet["signed"],packet["shifted"]
    distances={}
    for k, p in base.items():
        e=y-p
        reference=dot(e,e,mask,area)
        distances[k]=reference
        shifted_norm=dot(t[k],t[k],mask,area).sqrt()
        signed_norm=dot(s[k],s[k],mask,area).sqrt()
        balanced_t=t[k]*(signed_norm/shifted_norm.clamp_min(1e-14))[:,None,:,None,None]
        variants={"signed":s[k],"shifted":t[k],"mask_matched_shifted":balanced_t}
        if k=="calibrated":
            variants["signed_outside_updates"]=packet["ortho"]
        for arm,d in variants.items():
            a=dot(e,d,mask,area)
            pwr=dot(d,d,mask,area)
            utility=2*a-pwr
            true_budget=packet["budget"]
            g=true_budget/rms(d).clamp_min(1e-14)
            rho=a/pwr.clamp_min(1e-20)
            pos=torch.minimum(rho.clamp_min(0),g)
            sign=torch.maximum(torch.minimum(rho,g),-g)
            score=dot(e-d,e-d,mask,area)
            torch.testing.assert_close(score,reference-utility,rtol=6e-6,atol=1e-8)
            output.append(append(lead_meta,dict(base_mse=reference,mse=score,dot=a,energy=pwr,utility=utility,
                               ray_positive=reference-2*a*pos+pwr*pos.square(),
                               ray_signed=reference-2*a*sign+pwr*sign.square(),
                               full_rms=rms(d),area=area,cap=true_budget),seed=seed,scope=scope,center=k,variant=arm))
    path=[]
    for a,b in PAIRS:
        def utility(c,d):
            return 2*dot(y-base[c],s[d],mask,area)-dot(s[d],s[d],mask,area)
        aa,ab,ba,bb=(utility(a,a),utility(a,b),utility(b,a),utility(b,b))
        center_effect=.5*(ba-aa+bb-ab)
        action_effect=.5*(ab-aa+bb-ba)
        calib_a=dot(base[b]-base[a],s[a],mask,area)
        calib_b=dot(base[b]-base[a],s[b],mask,area)
        torch.testing.assert_close(center_effect+action_effect,bb-aa,rtol=4e-6,atol=5e-10)
        torch.testing.assert_close(center_effect,-calib_a-calib_b,rtol=4e-5,atol=3e-9)
        components=dict(utility_aa=aa,utility_ab=ab,utility_ba=ba,utility_bb=bb,
                        center_effect=center_effect,action_effect=action_effect,total_delta=bb-aa,
                        same_action_dot_a=calib_a,same_action_dot_b=calib_b,
                        base_mse_a=distances[a],base_mse_b=distances[b])
        path.append(append(lead_meta,components, seed=seed,scope=scope,from_center=a,to_center=b))
    return pd.concat(output,ignore_index=True),pd.concat(path,ignore_index=True)


def on_held():
    setup()
    torch.set_num_threads(4)
    helper=Support()
    cache=held_archive()
    panels={}
    for s in SEEDS:
        for j in range(4):
            scope,rows,p,f,ref=held_fold(j,s,cache)
            metadata,_,_,reference,_=loaded_bridge(j)
            all_ids=metadata.index[metadata.panel.eq(scope)].to_numpy()
            selected=np.flatnonzero(metadata.panel.eq(scope)&metadata.group.isin(SPLITS[j]))
            assert base_meta(metadata.iloc[selected]).input_sha256.tolist()==rows.input_sha256.tolist()
            which=np.searchsorted(all_ids,selected)
            w,fac,scalar,identity=locked(s,j)
            d=(forecast(p,w)-p.mean).cuda()
            x=cache[2]["x"][selected].cuda()
            _,_,_,strong=inputs(p,x,ref["native"].cuda(),d,fac,scalar,1.)
            b=reference[scope]
            points=dict(native=ref["native"].cuda(),simple=ref["simple_refit"].cuda(),
                        direct=b["strong_direct"][which].cuda(),history=cache[2]["h"][selected].cuda(),
                        blend=strong["fixed_half"],calibrated=strong["two_band_scale"])
            fold_score=BRIDGE/str(s)/str(j)
            coeff=trusted(fold_score,"paired_leads.csv.gz")
            assert not set(coeff["source_groups"])&set(coeff["held_groups"])
            p_=actions(x,points,d,helper,coeff["scalars"])
            panels.setdefault(scope,set()).update(rows.input_sha256.tolist())
            use=rows[["file","group","rate","origin","input_sha256"]].reset_index(drop=True)
            absolute,dag=checked_score(p_,f.cpu(),use,s,scope)
            check=absolute.query('variant=="signed" and center=="calibrated"')
            previous=pd.read_csv(fold_score/"paired_leads.csv.gz").query('variant=="signed" and task=="future"')
            same=check.merge(previous,on=["file","input_sha256","lead"],validate="one_to_one")
            assert len(same)==len(check)
            np.testing.assert_allclose(same.base_mse,same.reference,rtol=6e-6,atol=4e-9)
            loc=OUT/str(s)/str(j)
            loc.mkdir(exist_ok=True,parents=True)
            absolute.to_csv(loc/"lead_risk.csv.gz",index=False,compression=GZIP)
            dag.to_csv(loc/"lead_decomposition.csv.gz",index=False,compression=GZIP)
            save(loc,seed=s,fold=j,scope=scope,n_windows=len(rows),invalid_leads=p_["invalid_leads"],
                 source_coefficients=filestamp(fold_score/"receipt.json"),model_hashes=identity,
                 code=filestamp(__file__),new_native_denoises=0,new_confirmation_opened=0)
            print(s,j,scope,len(rows),"observed and issued forecasts scored",flush=True)
    assert {k:len(v) for k,v in panels.items()}=={"measured_original":64,"measured_expanded":32}


@torch.inference_mode()
def issue_old():
    from dataset_v5 import LOCAL

    setup()
    torch.set_num_threads(4)
    helper=Support()
    old,note=trusted_bank("poitiers_inputs")
    orig,previous=trusted_bank("poitiers_predictions")
    assert old["rows"]==orig["rows"] and not previous["read_future"] and not note["used_future"]
    f=note["scale"]
    o=old["raw"]
    raw=common(pd.DataFrame(dict(rate=[2]*len(old["rows"]))),o)
    loc=OUT/"poitiers"
    loc.mkdir(exist_ok=True,parents=True)
    bank={}
    for s in SEEDS:
        z=orig["fields"]
        vals=dict(native=raw["native"].cuda()/f,simple=o["simple"].cuda()/f,direct=o["v"].cuda()/f,
                  history=raw["h"].cuda()/f,blend=z[f"{s}/fixed_half"].cuda(),calibrated=z[f"{s}/two_band_scale"].cuda())
        d=z[f"{s}/matched_ridge"].cuda()-vals["blend"]
        coeff=trusted(BRIDGE/str(s)/"3","paired_leads.csv.gz")["scalars"]
        bank[str(s)]=actions(raw["x"].cuda(),vals,d,helper,coeff)
    path=LOCAL/"fixed_blend_residual"/"phase_forecast_ladder_poitiers.pt"
    tmp=path.with_suffix(".part")
    torch.save(bank,tmp)
    tmp.replace(path)
    save(loc,bank=path.name,bank_sha=filestamp(path),base_predictions=filestamp(OUT.parent.parent/"persistent_phase"/"transfer"/"poitiers"/"receipt.json"),
         future_labels_opened=False,code=filestamp(__file__),new_native_denoises=0,
         new_confirmation_opened=0)
    print("Old Poitiers forecast ladder locked",flush=True)


def score_old():
    from dataset_v5 import LOCAL
    from poitiers_refinement import old_data

    torch.set_num_threads(4)
    loc=OUT/"poitiers"
    note=json.loads((loc/"receipt.json").read_text())
    bank=LOCAL/"fixed_blend_residual"/note["bank"]
    assert not note["future_labels_opened"] and filestamp(bank)==note["bank_sha"]
    point=torch.load(bank,map_location="cpu",weights_only=True)
    old,y_sha,v=old_data(True)
    meta=pd.DataFrame(old["rows"])[["file","group","origin"]].assign(rate=2)
    scores,traces=[],[]
    for s,inputs_ in point.items():
        a,b=checked_score(inputs_,v["y"],meta,int(s),"poitiers",v["mask"])
        scores.append(a)
        traces.append(b)
    out=loc/"score"
    out.mkdir(exist_ok=True)
    pd.concat(scores,ignore_index=True).to_csv(out/"lead_risk.csv.gz",index=False,compression=GZIP)
    pd.concat(traces,ignore_index=True).to_csv(out/"lead_decomposition.csv.gz",index=False,compression=GZIP)
    save(out,issued=filestamp(loc/"receipt.json"),truth=y_sha,code=filestamp(__file__),
         new_native_denoises=0,new_confirmation_opened=0)
    print("Old Poitiers original masks scored after issuance",flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode",choices=("held","old_issue","old_score"))
    {"held":on_held,"old_issue":issue_old,"old_score":score_old}[p.parse_args().mode]()
