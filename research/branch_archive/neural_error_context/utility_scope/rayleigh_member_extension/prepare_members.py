"""Register content-unique training windows and issue one native trajectory each."""

from context_data import load_groups

from collections import defaultdict
from hashlib import sha256
import inspect
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import torch

from coverage_design import ARCH
from dense_hindcast import support_error
from episode_data import Support
from fit_dynamic import setup
from fit_phase import GZIP, save, trusted
from kinematics_data import digest
from phase_regime_data import PHYSICAL, REFERENCES
from revision_data import ReferenceIssue
from utility_scope.activity_transitions.register import velocity

HERE = Path(__file__).resolve().parent
SOURCE = HERE.parent/"rayleigh_source_coverage"
REG = SOURCE/"member_extension"
OUT = HERE/"source_cache"
STARTS = (0,48,96,160)


def hash_array(a):
    return sha256(np.ascontiguousarray(a.numpy()).tobytes()).hexdigest()


def frame_hashes(window):
    for frame in window.transpose(0,1).contiguous():
        # Uniform initial frames do not identify an independent trajectory.
        if frame.flatten(1).amax(1).eq(frame.flatten(1).amin(1)).all():
            continue
        yield hash_array(frame)


def frame_index(groups):
    out = defaultdict(set)
    for rows,values in groups:
        for i,r in enumerate(rows.itertuples()):
            label = (r.phase,r.domain,r.file)
            for field in ("x","y"):
                for key in frame_hashes(values[field][i]):
                    out[key].add(label)
    return out


def read_member(path,file,member,schedule):
    windows,rows = [],[]
    with h5py.File(path,"r") as f:
        shape = f["t1_fields/velocity"].shape
        assert shape[1:]==(200,512,128,2)
        x,y,t = (np.asarray(f[f"dimensions/{axis}"]) for axis in ("x","y","time"))
        assert np.allclose([x[0],x[-1],y[0],y[-1]],[0,4,0,1])
        assert np.min(np.diff(x))>0 and np.min(np.diff(y))>0 and np.min(np.diff(t))>0
        assert t.ndim==1 and len(t)==200
        ra,pr = (float(f.attrs[k]) for k in ("Rayleigh","Prandtl"))
        for k in schedule:
            times = t[k:k+40]
            value = velocity(f,{"domain":"rayleigh_benard","member":member},k,k+40).transpose(0,1).contiguous()
            assert value.shape==(2,40,32,64) and value.isfinite().all()
            xval,yval = value[:,:20].contiguous(),value[:,20:].contiguous()
            windows.append((xval,yval))
            rows.append(dict(file=file,member=member,origin=k,domain="rayleigh_benard",phase="fit",role="train",
                             group="rayleigh_benard",modality="numerical",rate=1,panel="canonical",stratum="canonical",
                             rayleigh=ra,prandtl=pr,observation_span=float(times[19]-times[0]),
                             physical_horizon=float(times[-1]-times[19]),clock_sha=sha256(times.tobytes()).hexdigest(),
                             input_sha256=hash_array(xval),target_sha256=hash_array(yval)))
    return rows,windows


def register_windows(src,bank,held):
    trusted(REG,"train_manifest.csv")
    trusted(REG,"reservations.csv")
    trusted(SOURCE/"registered","source_clock.csv")
    roster = pd.read_csv(REG/"train_manifest.csv")
    ladder = pd.read_csv(REG/"reservations.csv")
    clock = pd.read_csv(SOURCE/"registered"/"source_clock.csv")
    old = src[src.domain.eq("rayleigh_benard") & src.panel.eq("canonical")]
    assert set(roster.file)==set(old.file)==set(ladder.file)==set(clock.file)
    keys = set()
    for rows,values in [(src,bank),*held]:
        keys.update(rows.input_sha256)
        keys.update(rows.target_sha256)
    frames = frame_index([(src,bank),*held])
    accepted,fields,repeat,shadow = [],[],[],set()
    known_source = (("fit","rayleigh_benard"),)
    for file,g in roster.groupby("file",sort=True):
        raw = ARCH/"data"/"train"/file
        selected = ladder[ladder.file.eq(file)].sort_values("reservation_rank")
        initial = set(g.member)
        assert set(selected.head(3).canonical_member_slot)==initial
        assert selected.head(3).selected.all() and set(g.origin)==set(STARTS)
        for r in selected.itertuples():
            member = int(r.canonical_member_slot)
            assert member not in set(old[old.file.eq(file)].member)
            new,pack = read_member(raw,file,member,STARTS)
            clock_ref = clock[clock.file.eq(file)].set_index("origin")
            assert all((clock_ref.loc[row["origin"],"clock_sha"]==row["clock_sha"]).all() for row in new)
            assert all(row["rayleigh"]==r.rayleigh and np.isclose(row["prandtl"],r.prandtl) for row in new)
            exact = [key for row in new for key in (row["input_sha256"],row["target_sha256"]) if key in keys]
            fhashes = {key for link in pack for v in link for key in frame_hashes(v)}
            repeated = fhashes.intersection(frames)
            existing_source = any(label[:2] in known_source for key in repeated for label in frames[key])
            existing_held = any(label[0]!="fit" for key in repeated for label in frames[key])
            internal = fhashes.intersection(shadow)
            record = dict(file=file,member=member,rank=r.reservation_rank,window_matches=len(exact),
                          existing_frame_matches=len(repeated),same_source_frame=existing_source,
                          held_frame=existing_held,earlier_new_frames=len(internal))
            allow = not (exact or repeated or internal)
            repeat.append(dict(**record,accepted=allow))
            if not allow:
                continue
            accepted.extend(new)
            fields.extend(pack)
            shadow.update(fhashes)
            keys.update(key for row in new for key in (row["input_sha256"],row["target_sha256"]))
            if sum(a["file"]==file and a["accepted"] for a in repeat)==3:
                break
        assert sum(a["file"]==file and a["accepted"] for a in repeat)==3,file
    meta = pd.DataFrame(accepted)
    assert len(meta)==120 and meta.input_sha256.is_unique and meta.target_sha256.is_unique
    assert meta.groupby(["file","origin"]).size().eq(3).all()
    obs,truth = (torch.stack([a[i] for a in fields]) for i in range(2))
    return meta,obs,truth,pd.DataFrame(repeat)


@torch.inference_mode()
def issue(observed,net,short):
    results = {k:[] for k in (*REFERENCES,"error")}
    calls = 0
    for batch in observed.split(6):
        x = batch.cuda().contiguous()
        point = net(x)
        assert net.denoises==4*len(batch)
        calls += net.denoises
        for k in REFERENCES:
            v = point["strong_state_history" if k=="strict_history" else k]
            assert v.shape==x.shape and v.isfinite().all()
            results[k].append(v.cpu())
        r = support_error(x,short)
        assert r.shape==(len(x),2,4,32,64) and r.isfinite().all()
        results["error"].append(r.cpu())
    assert calls==4*len(observed)
    return {k:torch.cat(q) for k,q in results.items()},calls


def run():
    OUT.mkdir(exist_ok=True)
    if (OUT/"receipt.json").exists():
        trusted(OUT,"velocity_bank.pt")
        return
    (src,bank),held,settings,identity = load_groups(with_shear=True)
    rows,observed,truth,audit = register_windows(src,bank,held)
    audit.to_csv(OUT/"membership_audit.csv",index=False)
    rows.to_csv(OUT/"windows.csv.gz",index=False,compression=GZIP)
    print(f"{len(rows)} windows on {rows.file.nunique()} training originals passed deduplication.",flush=True)
    fields,nfe = issue(observed,ReferenceIssue(),Support())
    data = {"x":observed,"y":truth,**fields}
    assert set(data)==set(PHYSICAL)
    torch.save(data,OUT/"velocity_bank.pt")
    save(OUT,definition=digest(HERE/"PROTOCOL.md"),readout_source=digest(Path(inspect.getfile(ReferenceIssue))),
         code=digest(Path(__file__)),registry=digest(REG/"receipt.json"),data=identity,anchor=settings["anchor"],
         source_only_rows=len(rows),source_only=True,issue_function_has_target_parameter=False,
         cross_source_and_held_frame_check=True,uniform_frames_exempt=True,forecasts_condition_on_targets=False,
         new_native_denoises=nfe,new_confirmation_opened=0)
    print(f"{nfe} native denoising calls for {len(rows)} legal source issues.",flush=True)


if __name__=="__main__":
    setup()
    run()
