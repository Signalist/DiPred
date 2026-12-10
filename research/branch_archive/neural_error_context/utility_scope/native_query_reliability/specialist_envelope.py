"""Reconstruct and compare the prior strongest measured motion solver faithfully."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

HERE=Path(__file__).resolve().parent
OUT=HERE/"specialist_envelope"
SPECS=("measured_original","measured_expanded")
SEEDS=(42,7,109)
CASE=("scope","file","origin","rate")


def vec_sha(x):
    return sha256(x.float().cpu().contiguous().numpy().tobytes()).hexdigest()


def export():
    from acquire_poitiers import sha_file,write
    from dataset_v5 import LOCAL
    from episode_data import Support
    from fit_measured_scope import FOLDS, OUT as OLD, STRONG, design, format_inputs, load, part
    from fit_operator import predict,restore
    from train_prefix import configure

    configure()
    torch.set_num_threads(4)
    banks,anchored,_,zero,source=load()
    helper=Support()
    previous=banks[SPECS[0]]
    expanded=banks[SPECS[1]]
    design(previous,anchored,helper)
    design(expanded,[torch.stack((expanded["refs"][STRONG],zero),dim=1)]*3,helper)
    locations={}
    registers,fields=[],[]
    for seed in SEEDS:
        stored=OLD/str(seed)
        receipt=json.loads((stored/"receipt.json").read_text())
        expected=pd.read_csv(stored/"physical_leads.csv.gz")
        for fold in range(4):
            scope=SPECS[1] if fold==3 else SPECS[0]
            raw=banks[scope]
            idx=(np.arange(len(raw["rows"])) if fold==3 else
                 np.flatnonzero(raw["rows"].group.isin(FOLDS[fold])))
            target=format_inputs(part(raw,idx,0 if fold==3 else fold),"motion")
            weight=stored/str(fold)/"expanded_motion"
            assert sha_file(weight/"receipt.json")==receipt["fits"][f"{fold}/expanded_motion"]
            field=predict(restore(weight,480),target,list(range(len(idx))),"solve_aligned").cpu()
            y=raw["y"][idx]
            error=(field-y).square().mean((1,3,4)).numpy()
            m=raw["rows"].iloc[idx].reset_index(drop=True).assign(scope=scope,fold=fold,seed=seed,
                           x_bytes=[vec_sha(x) for x in raw["x"][idx]], y_bytes=[vec_sha(x) for x in y],
                           native_bytes=[vec_sha(x) for x in raw["refs"]["native"][idx]])
            left=m[list(CASE)].loc[m.index.repeat(20)].assign(lead=np.tile(np.arange(1,21),len(m)))
            left["mse_replayed"]=error.reshape(-1)
            prior=expected[(expected.scope==scope)&(expected.fold==fold)&(expected.arm=="expanded_motion")&
                           (expected.checkpoint==480)]
            left=left.merge(prior[[*CASE,"lead","mse"]],on=[*CASE,"lead"],validate="one_to_one")
            assert len(left)==len(prior)==len(m)*20
            np.testing.assert_allclose(left.mse_replayed,left.mse,atol=2e-9,rtol=8e-6)
            registers.append(m[[*CASE,"seed","fold","x_bytes","y_bytes","native_bytes"]])
            fields.append(field)
            locations[f"{seed}/{fold}"]=dict(weight=sha_file(weight/"step480.pt"),
                                               max_score_gap=float(abs(left.mse-left.mse_replayed).max()))
    OUT.mkdir(exist_ok=True)
    meta=pd.concat(registers,ignore_index=True)
    assert len(meta)==3*96 and not meta.duplicated([*CASE,"seed"]).any()
    meta.to_csv(OUT/"specialist_roster.csv",index=False)
    path=LOCAL/"mixed_piv_state"/"measured_motion_specialist_fields.pt"
    torch.save(torch.cat(fields),path)
    write(OUT/"export.json",dict(inputs=source,code=sha_file(Path(__file__)),cache=path.name,sha256=sha_file(path),
                    roster=sha_file(OUT/"specialist_roster.csv"),known_checkpoint_score_parity=locations,
                    exports_raw_observations=False,new_native_denoises=0,new_confirmation_opened=0))


def optimum(e,d,dims):
    dot=(e*d).mean(dims)
    power=d.square().mean(dims)
    coefficient=(-dot/power.clamp_min(1e-20)).clamp(0.,1.)
    native_risk=e.square().mean(dims)
    best=native_risk+2*coefficient*dot+coefficient.square()*power
    return best,coefficient


def compare():
    from dataset_v5 import LOCAL
    from fit_conditional_writes import OUT as FIXED,predict
    from fit_dynamic import setup
    from fit_mixed_piv import base_meta,subset
    from fit_phase import GZIP,output_rows,save,trusted
    from kinematics_data import digest
    from piv_bridge import CACHE,OUT as BRIDGE,SPLITS,loaded_bridge
    from score_blend import KEYS,read
    from score_mixed_piv import group_intervals
    from score_split_state import book,comparisons

    setup()
    known=json.loads((OUT/"export.json").read_text())
    path=LOCAL/"mixed_piv_state"/known["cache"]
    assert digest(path)==known["sha256"] and digest(OUT/"specialist_roster.csv")==known["roster"]
    fields=torch.load(path,map_location="cpu",weights_only=True)
    roster=pd.read_csv(OUT/"specialist_roster.csv")
    m=trusted(BRIDGE,"roster.csv.gz")
    b=CACHE/m["cache"]
    assert digest(b)==m["cache_sha256"]
    archived=torch.load(b,map_location="cpu",weights_only=True)["raw"]
    result,physical=[],[]
    for fold in range(4):
        scope=SPECS[1] if fold==3 else SPECS[0]
        m,packed,y,_,stamp=loaded_bridge(fold)
        idx=np.flatnonzero(m.panel.eq(scope)&m.group.isin(SPLITS[fold]))
        p=subset(packed,idx)
        obs=archived["x"][idx]
        native=archived["native"][idx]
        actual=y[idx]
        meta=m.iloc[idx].assign(scope=scope,x_bytes=[vec_sha(x) for x in obs],
                                y_bytes=[vec_sha(x) for x in actual],native_bytes=[vec_sha(x) for x in native])
        for seed in SEEDS:
            identified=roster[roster.seed.eq(seed)&roster.fold.eq(fold)].reset_index(names="field")
            idkeys=[*CASE,"x_bytes","y_bytes","native_bytes"]
            joined=meta.merge(identified,on=idkeys,validate="one_to_one")
            assert len(joined)==len(idx)==len(identified)
            assert joined.input_sha256.tolist()==meta.input_sha256.tolist()
            motion=fields[joined.field.to_numpy()].to(actual.device)
            e0=motion-actual
            source=FIXED/str(seed)/str(fold)
            learned,_,_=predict(p,"local_additive",source/"local_additive"/"step1440.pt")
            y=actual.cpu()
            centre=p.centre.cpu()
            meta_phys=base_meta(meta)
            for name,point in (("motion_specialist",motion),("native_additive",learned),
                               ("fixed_half",(motion+learned)*.5),("frozen_split",p.centre)):
                output_rows(physical,meta_phys,name,0,seed,point.cpu(),y,centre)
            error=learned-actual
            d=error-e0
            reduce=(1,2,3,4)
            oracle,weight=optimum(e0,d,reduce)
            per_lead,_=optimum(e0,d,(1,3,4))
            candidate=error.square().mean(reduce)
            previous=read(source/scope,"physical_leads.csv.gz").query('checkpoint==1440 and arm=="local_additive"')
            q=previous.groupby("input_sha256").mse.mean()
            np.testing.assert_allclose(candidate.cpu(),q.loc[meta.input_sha256],rtol=5e-6,atol=2e-9)
            scores=dict(motion_specialist_mse=e0.square().mean(reduce),native_additive_mse=candidate,
                        half_field_mse=(e0+.5*d).square().mean(reduce),oracle_window_mse=oracle,
                        oracle_lead_mse=per_lead.mean(1),oracle_native_additive_weight=weight)
            col=[*CASE,"group","input_sha256"]
            result.append(meta[col].assign(seed=seed,**{k:v.cpu().numpy() for k,v in scores.items()}))
    complete=pd.concat(result,ignore_index=True)
    key=["scope","group","file"]
    mcols=[c for c in complete if c.endswith("_mse")]
    original=complete.groupby([*key,"seed"])[mcols].mean().groupby(level=[0,1,2]).mean().reset_index()
    summary=original.groupby("scope")[mcols].mean().reset_index()
    for name in mcols:
        if name!="motion_specialist_mse":
            summary[name+"_relative_pct"]=100*(1-summary[name]/summary.motion_specialist_mse)
    raw=pd.DataFrame(physical)
    physical_pair=[]
    for scope,u in raw.groupby("scope"):
        entries=book(u,SEEDS)
        empty=pd.DataFrame(columns=KEYS)
        table=comparisons(entries,empty,checks={"fixed_half":("motion_specialist","native_additive","frozen_split")})
        physical_pair.append(group_intervals(table,entries,empty,u).assign(scope=scope))
    raw.to_csv(OUT/"physical_leads.csv.gz",index=False,compression=GZIP)
    pd.concat(physical_pair,ignore_index=True).to_csv(OUT/"paired_physical.csv",index=False)
    complete.to_csv(OUT/"windows.csv.gz",index=False,compression=GZIP)
    original.to_csv(OUT/"originals.csv",index=False)
    summary.to_csv(OUT/"physical_summary.csv",index=False)
    save(OUT,export=digest(OUT/"export.json"),code=digest(Path(__file__)),offline_oracle_only=True,seeds=list(SEEDS),shared_native_physical_bytes=True,
         new_native_denoises=0,new_confirmation_opened=0)
    print(summary.round(5).to_string(index=False),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase",choices=("export","compare"))
    globals()[p.parse_args().phase]()
