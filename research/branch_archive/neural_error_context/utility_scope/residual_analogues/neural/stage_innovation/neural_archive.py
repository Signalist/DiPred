"""Join the full archived measured split and its frozen point references."""

import json

import pandas as pd
import torch

from archive_stage import NATIVE, ROLES
from episode_data import Support
from fit_material import set_device
from frozen_inputs import load_registered
from history_basis import XOnlyCenter
from kinematics_data import digest
from projected_phase import short_issues
from revision_refs import compare_simple
from state_data import CACHE, file_hash, unpack

POINT_FIELDS=("native","ordinary_logit","fforma6","empirical","simple_refit","prior_final","strong_state_history")


@torch.inference_mode()
def canonical_bank():
    set_device()
    index_log=json.loads((NATIVE/"cache.json").read_text())
    helper=Support()
    history=XOnlyCenter()
    results=[]
    raw_identity={}
    for role in ROLES:
        point,label,identity=load_registered((role,),history,helper)
        flag=label.domain.eq("source").to_numpy()
        point={k:v[flag] for k,v in point.items()}
        label=label.loc[flag].reset_index(drop=True).assign(panel="canonical",stratum="canonical",shift=-1)
        path=CACHE/(role+".pt")
        sha=file_hash(path)
        assert sha==index_log["splits"][role]["cache"]
        native=torch.load(path,map_location="cpu",weights_only=False)
        keys=["file","origin"]
        metadata=pd.DataFrame(native["rows"]).assign(archive_row=lambda q:q.index)
        match=label.merge(metadata[[*keys,"archive_row"]],on=keys,how="left",validate="one_to_one")
        assert match.archive_row.notna().all() and len(match)==len(native["rows"])
        source=match.archive_row.to_numpy()
        assert torch.equal(point["x"].cpu(),native["x"][source]) and torch.equal(point["y"].cpu(),native["y"][source])
        skin={k:[] for k in ("stage66","stage33","stage0","linear")}
        gaps=[]
        for a in range(0,len(source),12):
            ix=source[a:a+12]
            z=native["f"][ix].cuda()
            mean=z.new_tensor(index_log["normalization"]["mean"]).reshape(1,2,1,1,1)
            std=z.new_tensor(index_log["normalization"]["std"]).reshape(1,2,1,1,1)
            for i,k in zip((4,6,8),("stage66","stage33","stage0")):
                u=unpack(z[...,i*32:(i+1)*32])*std+mean
                skin[k].append(u)
            skin["linear"].append(native["linear"][ix].cuda())
            difference=(skin["stage0"][-1]-point["native"][a:a+len(ix)]).abs().max().item()
            gaps.append(difference)
        assert max(gaps)<3e-6
        point.update({k:torch.cat(v) for k,v in skin.items()})
        compare_simple(point)
        point["support"]=torch.cat([short_issues(x.contiguous(),helper) for x in point["x"].split(24)])
        point["persistence"]=point["x"][:,:,-1:].expand_as(point["x"])
        point["past_mean"]=point["x"].mean(2,keepdim=True).expand_as(point["x"])
        raw_identity[role]=dict(archive=identity,sha=sha,windows=len(label),original_files=label.file.nunique(),max_stage0_error=max(gaps))
        results.append((point,label))
        print(role,"canonical real windows",len(label),flush=True)
    assert set(results[0][1].file).isdisjoint(results[1][1].file)
    return (*results,dict(archive=raw_identity,state_manifest=digest(NATIVE/"cache.json")))
