"""Load recorded controlled-cylinder conditions and already issued single-trajectory forecasts."""
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from acquire_poitiers import sha_file,write
from issue_strong import Context,device
from prepare_coverage import CACHE,CAD,ROOT as SOURCE,identity,key,load_raw,fingerprints
from run_innovations import read_json

ROOT=Path(__file__).resolve().parent
TRANSFER=ROOT.parent/"calibrated_transfer"
RAW_TRANSFER=Path("/tmp/dipred-calibrated-transfer-v1")
TARGET="numerical_controlled_cylinder"
LIBRARY=("native","strong_direct","simple_refit","linear","fixed_H","prior_final","ordinary_ridge","ordinary_logit",
         "fforma6","empirical","persistence","past_mean")
ROLES=("sim_fit","sim_validation","new_forcing")


def standard(role):
    data,note,receipt=load_raw(role)
    rows=data["meta"]
    idx=[j for j,r in enumerate(rows) if r["domain"]==TARGET]
    pick=torch.tensor(idx)
    ordered={a:data["refs"][pick,note["refs"].index(a)].contiguous() for a in LIBRARY}
    return [rows[i] for i in idx],dict(x=data["x"][pick].contiguous(),y=data["y"][pick].contiguous(),refs=ordered),receipt


@torch.inference_mode()
def added():
    issue=read_json(TRANSFER/"issue.json")
    labels=read_json(TRANSFER/"target.json")
    cache=RAW_TRANSFER/issue["issued_path"]
    y_cache=RAW_TRANSFER/labels["target_path"]
    assert sha_file(cache)==issue["issued_sha256"]==labels["issued_sha256"] and sha_file(y_cache)==labels["target_sha256"]
    assert [99,66,33,0]==issue["native_window_labels"] and issue["independent_confirmation_files_opened"]==labels["independent_confirmation_files_opened"]==0
    old=torch.load(cache,map_location="cpu",weights_only=False)
    target=torch.load(y_cache,map_location="cpu",weights_only=False)
    assert [key(r) for r in old["rows"]]==[key(r) for r in target["rows"]]
    data={k:old["prediction"][k] for k in LIBRARY if k not in ("fixed_H","prior_final")}
    device()
    ctx=Context()
    a=[]
    h=[]
    for i in range(0,len(old["rows"]),8):
        sl=slice(i,i+8)
        _,p=ctx(old["x"][sl].cuda(),data["native"][sl].cuda(),data["strong_direct"][sl].cuda(),benchmarks=False)
        a.append(p["prior_final"].cpu())
        h.append(p["fixed_H"].cpu())
    data.update(prior_final=torch.cat(a),fixed_H=torch.cat(h))
    combined=torch.stack([old["prediction"][f"motion_fit_clock__{s}"] for s in (42,7,109)])
    return old["rows"],dict(x=old["x"],y=target["y"],refs=data,additional_reference=combined),sha_file(TRANSFER/"issue.json")


def source_lock():
    return dict(code=sha_file(__file__),protocol=sha_file(ROOT/"PROTOCOL.md"),
                source={k:sha_file(CAD/f"{k}_identity.json") for k in ROLES[:-1]},
                transfer={k:sha_file(TRANSFER/k) for k in ("freeze.json","issue.json","target.json")},
                previous_panel=sha_file(SOURCE/"coverage_source.json"))


def load():
    path=CACHE/"deformation_source.pt"
    stamp=ROOT/"data.json"
    identity_=source_lock()
    if stamp.exists() and path.exists():
        s=read_json(stamp)
        assert s["identity"]==identity_ and s["cache"]==sha_file(path)
        return torch.load(path,map_location="cpu",weights_only=False)
    result={}
    seen={}
    records=[]
    periods=[]
    for role in ROLES:
        rows,data,archive=added() if role=="new_forcing" else standard(role)
        assert torch.isfinite(data["x"]).all() and torch.isfinite(data["y"]).all()
        assert torch.isfinite(torch.stack(list(data["refs"].values()))).all()
        table=pd.DataFrame(rows)
        assert not table.duplicated(["file","origin","rate","member"]).any()
        assert np.allclose(table.dt,table.rate*.02,atol=1e-6)
        for (_,b),t in table.groupby(["file","boundary"]):
            z=t.sort_values("rate").index.to_list()
            assert len(z)==2 and torch.equal(data["x"][z[0],:,1::2],data["x"][z[1],:,-10:])
            assert torch.equal(data["y"][z[0],:,1::2],data["y"][z[1],:,:10])
        content=fingerprints(rows,data["x"],data["y"])
        can=table.file.map({r["file"]:identity(r) for r in rows})
        good=[]
        for f,part in table.groupby("file"):
            k=can.loc[part.index[0]]
            overlap=max((len(content[k]&w) for w in seen.values()),default=0)
            match=k in seen
            retain=not match and overlap<5
            records.append(dict(role=role,file=f,frequencies=float(f[:-3].split("_")[-1]),
                                windows=len(part),included=retain,exact_shared_fields=overlap,same_original=match))
            if retain:
                good.extend(part.index.to_list())
                seen[k]=content[k]
        good=sorted(good)
        assert len(good)>0
        extra=data.get("additional_reference")
        data=dict(x=data["x"][good],y=data["y"][good],refs={k:v[good] for k,v in data["refs"].items()},
                  rows=[dict(rows[i],role=role,frequency_hz=float(rows[i]["file"][:-3].split("_")[-1])) for i in good])
        # The three motion checkpoints are kept as a seed average of risk, not a field ensemble.
        if extra is not None:
            data["additional_reference"]=extra[:,good]
        periods.append(dict(role=role,files=len({r["file"] for r in data["rows"]}),windows=len(good),archive=archive))
        result[role]=data
        print(role,len(good),"matched controlled-cylinder windows",flush=True)
    file=ROOT/"sources.csv"
    pd.DataFrame(records).to_csv(file,index=False)
    partial=path.with_suffix(".part")
    torch.save(result,partial)
    partial.replace(path)
    write(stamp,dict(identity=identity_,cache=sha_file(path),records=periods,file_table=sha_file(file),new_native_denoises=0))
    return result
