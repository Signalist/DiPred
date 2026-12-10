"""Lock usable already-issued shear training originals before an equal-budget transfer test."""

from pathlib import Path

import pandas as pd
import torch

from episode_data import Support
from fit_dynamic import setup
from fit_members import HERE, source_bank
from fit_phase import GZIP, save
from history_basis import XOnlyCenter
from kinematics_data import digest
from prepare_members import frame_index, frame_hashes
from replay_transfer import transfer_data

OUT = HERE/"shear_source_preflight"


def run():
    _,src,fields,held,_,identity = source_bank()
    train,values,earlier = transfer_data("train","shear_flow",XOnlyCenter(),Support())
    train = train.assign(phase="fit",role="train")
    known = [(src,fields),*held]
    files = {f for rows,_ in known for f in rows.file}
    assert set(train.file).isdisjoint(files)
    exact = {h for rows,_ in known for key in ("input_sha256","target_sha256") for h in rows[key]}
    frames = frame_index(known)
    hashes = {k:torch.stack([f.contiguous() for f in values[k]]) for k in ("x","y")}
    hits = []
    for i,row in enumerate(train.itertuples()):
        repeated = {f for key in hashes for f in frame_hashes(hashes[key][i]) if f in frames}
        hits.append(dict(file=row.file,member=row.member,origin=row.origin,
                         duplicate_full=row.input_sha256 in exact or row.target_sha256 in exact,
                         duplicate_known_frames=len(repeated)))
    checks = pd.DataFrame(hits)
    allow = ~checks.duplicate_full & checks.duplicate_known_frames.eq(0)
    manifest = train[allow].copy()
    assert not manifest.input_sha256.duplicated().any() and not manifest.target_sha256.duplicated().any()
    assert not manifest.empty and manifest.dt.gt(0).all() and manifest.rate.eq(1).all()
    manifest["physical_horizon"] = manifest.dt*manifest.rate*20
    OUT.mkdir(exist_ok=True)
    manifest.to_csv(OUT/"manifest.csv.gz",index=False,compression=GZIP)
    checks.assign(eligible=allow).to_csv(OUT/"content_audit.csv",index=False)
    save(OUT,code=digest(Path(__file__)),historical_training_only=True,data=identity,shear=earlier,
         windows=len(manifest),originals=manifest.file.nunique(),new_native_denoises=0,new_confirmation_opened=0)
    print(manifest.groupby(["dt","physical_horizon"]).file.agg(["size","nunique"]).to_string(),flush=True)


if __name__=="__main__":
    setup()
    run()
