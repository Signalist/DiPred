"""Reconcile fit receipts and replay the independent target-free entry on a real window."""

import argparse
import json
from pathlib import Path
import subprocess
import sys
import tempfile
from time import perf_counter

from PIL import Image
import numpy as np
import pandas as pd
import torch

from calibration_data import held_archive
from differential_data import Support
from fit_dynamic import setup
from fit_phase import trusted
from local_ceiling import OUT as CEILING, read_bank
from phase_basis import oracle
from stage_refinement_fields import filestamp

from innovation_packets import numeric_inputs
from issue_rank_state import prepare
from native_after_history import ASSAY
from rank_model import ARMS, EnvelopeReader
from rank_packets import measured
from run_rank_state import HERE, OUT, STEPS, card, identity_state, predict


def read_published(path):
    facts=json.loads(path.read_text())
    for key in ("new_native_denoises","new_confirmation_opened"):
        assert facts[key]==0
    for k,x in facts["products"].items():
        assert filestamp(path.parent/k)==x
    return facts


def verify_fits():
    fits=sorted((OUT/"fits").glob("*/*/leads.csv.gz"))
    seeds,parameters,updates=set(),set(),0
    for p in fits:
        path=p.parent
        record=read_published(path/"receipt.json")
        seeds.add(record["seed"])
        assert record["scripts"]==identity_state()["scripts"]
        assert not set(record["source_groups"])&set(record["held_groups"])
        assert not set(record["source_files"])&set(record["held_files"])
        assert record["source_oof_history"]
        draws=pd.read_csv(path/"draws.csv",header=None)
        assert draws.shape==(STEPS[-1],8) and draws.max().max()<record["source_windows"]
        assert draws.min().min()>=0
        out=pd.read_csv(p)
        assert set(out.arm)=={"frozen",*ARMS} and set(out.checkpoint)==set(STEPS)
        assert out.groupby(["file","origin","rate","arm","checkpoint"]).lead.nunique().eq(20).all()
        init=[]
        for arm in ARMS:
            loc=path/arm
            job=read_published(loc/"receipt.json")
            updates+=job["updates"]
            parameters.add(job["parameters"])
            learn=pd.read_csv(loc/"train.csv")
            check=pd.read_csv(loc/"validation.csv")
            assert len(learn)==len(draws) and np.isfinite(learn.to_numpy()).all()
            assert learn.loc[0,"correction_energy"]==0.0 and learn.loc[1,"encoder_grad"]>0.0
            assert learn.loc[1,"cell_grad"]>0.0 and learn.loc[1,"grad"]>0.0
            assert check.loc[0,"update"]==0 and check.loc[0,"correction_energy"]==0
            init.append(check.loc[0,"original_equal_mse"])
            assert set(STEPS)<=set(check["update"])
            file=loc/f"step{STEPS[-1]}.pt"
            state=torch.load(file,map_location="cpu",weights_only=True)
            assert sum(t.numel() for t in state.values())==sum(t.numel() for t in EnvelopeReader().parameters())
        assert max(init)==min(init)
    assert len(parameters)==1 and len(fits)==4*len(seeds)
    return sorted(seeds),parameters.pop(),updates


def canonical_check():
    with torch.no_grad():
        scope,reg,target,q,_=measured(42,0,held_archive(),Support())
        pack=q["features"]["native"]
        d=(target-q["center"]).contiguous()
        e=oracle(pack["basis"],d,q["physical_cap"]).cpu().numpy()
        previous=CEILING/scope/"42"/"0"
        trusted(previous,"leads.csv.gz")
        old=pd.read_csv(previous/"leads.csv.gz").query('arm=="global_envelopes_native"')
        info=reg[["file","origin","rate"]].loc[reg.index.repeat(20)].assign(lead=np.tile(np.arange(1,21),len(reg)),
                                                    canonical_gain=e.flatten())
        both=info.merge(old,on=["file","origin","rate","lead"],validate="one_to_one")
        assert len(both)==len(old)
        reference=(both.reference-both.oracle_mse).to_numpy()
        np.testing.assert_allclose(both.canonical_gain,reference,rtol=2e-4,atol=5e-9)
        return float(np.abs(both.canonical_gain-reference).max())


def verify_numeric_refit():
    root=OUT/"numeric_group_refit"
    record=trusted(root,"paired.csv")
    assert record["used_development_labels"] and record["code"]==filestamp(HERE/"numeric_rank_refit.py")
    _,m,_=numeric_inputs()
    seen=set()
    updates=0
    for p in sorted(root.glob("*/leads.csv.gz")):
        r=trusted(p.parent,p.name)
        g=r["held_group"]
        assert set(r["training_groups"])==set(m.group)-{g}
        assert g not in seen
        seen.add(g)
        raw=pd.read_csv(p)
        assert set(raw.group)=={g}
        assert r["held_windows"]==len(m[m.group.eq(g)])
        assert r["training_windows"]==len(m[m.group.ne(g)])
        assert raw.groupby(["file","origin","rate","arm","checkpoint"]).lead.nunique().eq(20).all()
        arms=set()
        for folder in p.parent.glob("*/receipt.json"):
            facts=read_published(folder)
            arms.add(facts["arm"])
            updates+=facts["updates"]
            assert facts["source_windows"]==r["training_windows"]
            assert len(pd.read_csv(folder.parent/"train.csv"))==STEPS[-1]
        assert arms==set(raw.arm)-{"frozen"}
    assert seen==set(m.group)
    return dict(groups=len(seen),originals=m.file.nunique(),windows=len(m),optimizer_updates=updates)


def inference_check(seed):
    from dataset_v5 import LOCAL

    folder=OUT/"transfer"/"numeric"
    r=read_published(folder/"receipt.json")
    raw,m,_=numeric_inputs()
    before=read_bank(ASSAY,"numeric")[str(seed)]
    b=raw["predictions"]
    selected=slice(0,1)
    names={"observed":raw["x"],"native":b["native"],"history":b["spatial_history"],"blend":b["spatial_midpoint"],
           "phase":b[f"history__{seed}"],"intermediate":b[f"frozen_calibrated__{seed}"],
           "history_plane":before["bands"]["history_innovation"],"history_action":before["actions"]["history_support"],
           "anchor":before["point"]["history_support"],"original_cap":before["budget"],"active":before["rank"],
           "rate":torch.as_tensor(m.rate.to_numpy())}
    packet={k:v[selected] for k,v in names.items()}
    path=LOCAL/"fixed_blend_residual"/r["bank"]
    assert filestamp(path)==r["bank_sha"]
    archived=torch.load(path,map_location="cpu",weights_only=True)[seed][STEPS[-1]]
    key="signed_recurrent1"
    weights=[card(seed,f)/key/f"step{STEPS[-1]}.pt" for f in range(4)]
    with tempfile.TemporaryDirectory(prefix="dipred-rank6-audit-") as tmp:
        cache=Path(tmp)/"observed.pt"
        out=Path(tmp)/"prediction.pt"
        torch.save(packet,cache)
        argv=[sys.executable,str(HERE/"issue_rank_state.py"),str(cache),str(out),"--arm",key,
              "--fields-sha",filestamp(cache),"--weights",*[str(p) for p in weights]]
        subprocess.run(argv,check=True)
        trial=torch.load(out,map_location="cpu",weights_only=True)
        assert trial["extra_native_calls"]==0
        field=archived["point"][key][selected]
        assert trial["point"].shape == field.shape
        assert trial["forecast_input"]==filestamp(cache)
    torch.testing.assert_close(trial["point"]-packet["anchor"],trial["correction"],rtol=2e-5,atol=3e-8)
    reference_delta=archived["action"][key][selected]
    diff=trial["correction"]-reference_delta
    difference=float(diff.square().mean().sqrt())
    relative_error=float(difference/reference_delta.square().mean().sqrt())
    assert diff.abs().max()<2e-6 and relative_error<5e-4
    full=prepare(names)
    single=prepare(packet)
    feature_delta={term:float((single["features"]["native"][term]-full["features"]["native"][term][selected]).abs().max())
                   for term in ("basis","projector","query","signed")}
    fit=[torch.load(p,map_location="cpu",weights_only=True) for p in weights]
    same_point,same_delta=predict(full,key,fit)
    torch.testing.assert_close(same_point,archived["point"][key],rtol=1e-6,atol=2e-8)
    torch.testing.assert_close(same_delta,archived["action"][key],rtol=2e-6,atol=2e-8)
    del full,single
    table={}
    for arm in ARMS:
        recipes=[torch.load(card(seed,j)/arm/f"step{STEPS[-1]}.pt",map_location="cpu",weights_only=True)
                 for j in range(4)]
        packed=prepare(packet)
        predict(packed,arm,recipes[:1])
        torch.cuda.synchronize()
        times=[]
        for _ in range(20):
            start=perf_counter()
            predict(packed,arm,recipes[:1])
            torch.cuda.synchronize()
            times.append(1e3*(perf_counter()-start))
        table[arm]=float(np.median(times))
    pack_times=[]
    for _ in range(12):
        start=perf_counter()
        prepare(packet)
        torch.cuda.synchronize()
        pack_times.append(1e3*(perf_counter()-start))
    return dict(independent_cli_max_abs_point_difference=float((trial["point"]-field).abs().max()),
                independent_single_vs_batch_delta_rms=difference,
                independent_single_vs_batch_relative_delta_rms=relative_error,
                query_difference_single_vs_batch=feature_delta,
                equal_batch_issuance_parity=True,
                cached_single_window_pack_gpu_ms=float(np.median(pack_times)),
                one_head_cached_pack_median_wall_ms=table)


def run():
    a=argparse.ArgumentParser(description=__doc__)
    a.parse_args()
    setup()
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32=False
    paths=sorted(OUT.rglob("receipt.json"))
    for p in paths:
        read_published(p)
    checked,params,total=verify_fits()
    points=pd.read_csv(OUT/"figures"/"curves.csv")
    assert points.groupby(["scope","rate","arm","checkpoint"]).lead.nunique().eq(20).all()
    for p in (OUT/"figures").glob("*.png"):
        with Image.open(p) as im:
            assert im.size==(1500,600)
    figures=len(list((OUT/"figures").glob("*.png")))
    assert figures==21
    district=verify_numeric_refit()
    there=dict(seeds=checked,parameters_per_head=params,measured_optimizer_updates=total,
               numeric_crossfit=district,receipts=len(paths),figures=figures,
               canonical_oracle_max_abs_risk_gain_difference=canonical_check(),
               runtime=inference_check(checked[0]),new_native_denoises=0,new_confirmation_opened=0,
               scripts={**identity_state()["scripts"],**{p:filestamp(HERE/p)
                  for p in ("assess_rank_state.py","verify_rank_state.py","issue_rank_state.py",
                            "numeric_rank_refit.py","audit_rank_actions.py","audit_source_fit.py","env.sh")}})
    (HERE/"verification.json").write_text(json.dumps(there,indent=2,sort_keys=True)+"\n")
    print(json.dumps(there,indent=2,sort_keys=True),flush=True)


if __name__=="__main__":
    run()
