"""Screen already issued measured windows for original and physical overlap."""

from collections import defaultdict
from hashlib import blake2b

import numpy as np
import pandas as pd

from audit_coverage import write
from fit_phase import save, trusted
from issue_anchor import data
from kinematics_data import digest
from piv_bridge import HERE, SPLITS, load
from preflight_sim_source import enough
from prepare_members import hash_array
from register_state_source import OUT as NUMBERED

OUT=HERE/"data_audit"
TILE=8
STRIDE=4
QUANTA=32


def identity(r):
    return str(r["domain"]),str(r["file"])


def frames(rows,x,y):
    grouped=defaultdict(dict)
    for r,a,b in zip(rows,x,y):
        label=identity(r)
        for f in list(a.transpose(0,1))+list(b.transpose(0,1)):
            if enough(f):
                q=f.contiguous()
                grouped[label].setdefault(hash_array(q),q)
    return grouped


def tiles(frame):
    x=frame.numpy()
    patches=np.lib.stride_tricks.sliding_window_view(x,(TILE,TILE),axis=(1,2))[:,::STRIDE,::STRIDE]
    flat=patches.transpose(1,2,0,3,4).reshape(-1,2,TILE*TILE)
    centred=flat-flat.mean(axis=-1,keepdims=True)
    sizes=np.square(centred).mean(axis=(1,2),keepdims=True)**.5
    active=sizes[:,0,0] > 1e-5
    sig=np.rint(QUANTA*centred[active]/sizes[active]).astype("<i2").reshape(-1,2*TILE*TILE)
    return {blake2b(row.tobytes(),digest_size=16).hexdigest() for row in sig}


def candidate_tiles(source,held):
    memo=defaultdict(list)
    for skey,ff in source.items():
        for frame_hash,f in ff.items():
            for tile in tiles(f):
                memo[tile].append((skey,frame_hash))
    hits=defaultdict(lambda:[set(),set(),set()])
    for hkey,ff in held.items():
        for frame_hash,f in ff.items():
            for tile in tiles(f):
                for source_key,source_hash in memo.get(tile,()):
                    h=hits[source_key,hkey]
                    h[0].add(source_hash)
                    h[1].add(frame_hash)
                    h[2].add(tile)
    evidence=[]
    for (a,b),(x,y,z) in sorted(hits.items()):
        if min(len(x),len(y))>=3 and len(z)>=12:
            evidence.append(dict(source="/".join(a),held="/".join(b),distinct_source_frames=len(x),
                                 distinct_held_frames=len(y),distinct_normalized_tiles=len(z)))
    return evidence


def run():
    bank,stamp=load()
    src=bank["source_new"]
    source=frames(src["rows"],src["x"],src["y"])
    held={}
    for key in ("measured_original","measured_expanded"):
        q=bank[key]
        held.update(frames(q["rows"],q["x"],q["y"]))
    registered=set()
    bookmarks={}
    for key in ("source","development","simulation"):
        r,z,opening=data(key)
        bookmarks[key]=opening
        keep=frames(r.to_dict("records"),z["x"],z["y"])
        for a,b in keep.items():
            registered.update(b)
            if a[0].startswith("real_"):
                held.setdefault(a,{}).update(b)
        print(key,"approved baseline frames screened",sum(map(len,keep.values())),flush=True)
    assert source.keys().isdisjoint(held.keys())
    all_frames=set.union(registered,*[set(q) for q in held.values()])
    full=[]
    for label,f in sorted(source.items()):
        full.append(dict(source="/".join(label),source_distinct_frames=len(f),
                         exact_frame_overlap=len(set(f).intersection(all_frames))))
    local=candidate_tiles(source,held)
    trusted(NUMBERED,"registered.csv.gz")
    known=pd.read_csv(NUMBERED/"registered.csv.gz")
    numeric=known[known.domain.eq("numerical_controlled_cylinder")]
    m=pd.DataFrame(src["rows"])
    clocks=pd.concat((numeric.assign(medium="numeric"),m.assign(medium="measured")),ignore_index=True)
    ranges=clocks.groupby(["medium","rate"]).dt.agg(["min","max"]).reset_index()
    assert ((clocks.dt-clocks.rate*.02).abs()<2e-5).all()
    sel=[]
    for j,groups in enumerate(SPLITS):
        admitted=m[~m.group.isin(groups)]
        tested=pd.concat([pd.DataFrame(bank[k]["rows"]) for k in ("measured_original","measured_expanded")])
        tested=tested[tested.group.isin(groups)]
        assert set(admitted.file).isdisjoint(tested.file)
        sel.append(dict(fold=j,held_reynolds_groups=list(groups),training_piv_windows=len(admitted),
                        training_piv_originals=admitted.file.nunique(),held_piv_windows=len(tested),
                        held_piv_originals=tested.file.nunique()))
    OUT.mkdir(exist_ok=True)
    pd.DataFrame(full).to_csv(OUT/"exact_complete_frames.csv",index=False)
    pd.DataFrame(local,columns=["source","held","distinct_source_frames","distinct_held_frames",
                                "distinct_normalized_tiles"]).to_csv(OUT/"local_similarity_candidates.csv",index=False)
    ranges.to_csv(OUT/"clock_by_medium.csv",index=False)
    write(OUT/"groups.json",sel)
    assert not any(row["exact_frame_overlap"] for row in full),full
    assert not local,local
    save(OUT,source=stamp,bookmarks=bookmarks,code=digest(HERE/"audit_mixed_piv_data.py"),
         source_originals=len(source),exact_compared_nonuniform_frame_hashes=len(all_frames),
         source_distinct_complete_frames=sum(map(len,source.values())),
         local_grid_stride=STRIDE,local_tile=[TILE,TILE],local_tested_against_measured_originals=len(held),
         local_candidate_threshold=dict(each_side_frames=3,distinct_normalized_tiles=12),
         local_test_scope="existing aligned projection and stride-aligned patches; neither arbitrary regridding nor pretraining membership",
         additional_frames_acquired=0,new_native_denoises=0,new_confirmation_opened=0)
    print("PIV full-frame and local-tile audits passed",len(source),len(local),flush=True)


if __name__=="__main__":
    run()
