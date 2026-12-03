"""Separate stage-readout corrections from per-frame forecast-amplitude changes."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from flow import CHECKPOINT, PROTOCOL, Native, fields, sha
from .data import groups
from .foil_archive import part
from .signed_field_recurrence import UNIT
from .single_window_condition_transport import load_condition
from .single_window_endpoint import BASE, MASK, center, drop_early
from .single_window_endpoint_transfer import TAG as ENDPOINT
from .single_window_frozen_observer import state_scores
from .single_window_lead_transfer import METRICS
from .single_window_residual import BATCH, FRAMES, checkpoint, measures, summarize
from .single_window_ridge_state import TAG as RIDGE, reconstruction
from .single_window_ridge_transfer import TAG as FIRST, digest
from .single_window_split_origins import TAG as ORIGINS
from .single_window_stage_linear import ARMS as TRAINED, TAG as LINEAR
from .single_window_stage_observer import project, trajectory_features
from .single_window_supervised_state_transfer import paired
from .single_window_transport_transfer import registered_cases
from .train_signed_field import R

TAG = "single_window_stage_amplitude"
ARMS = ("linear_decoder", "linear_visible", "linear_clean")
METRICS = (*METRICS, "low_mse", "low_lag1")
PAIRS = tuple((model, BASE) for model in (*ARMS, MASK))
PAIRS += tuple((f"{arm}_{part}", BASE) for arm in (*ARMS, MASK) for part in ("amplitude", "direction"))
PAIRS += (("linear_decoder_direction", "linear_visible_direction"),
          ("linear_decoder_direction", "linear_clean_direction"),
          ("linear_decoder", "linear_decoder_amplitude"),
          ("linear_decoder", "linear_decoder_direction"),
          (MASK, f"{MASK}_amplitude"))


class AmplitudeSpace:
    """All centered framewise scalar changes to the raw and fixed fields."""

    def __init__(self, raw, fixed):
        self.shape = raw.shape
        self.vectors = torch.stack((raw.flatten(2), fixed.flatten(2)), dim=2).double()
        flat = self.vectors.flatten(1,2)
        support = torch.eye(FRAMES, device=raw.device, dtype=torch.float64)
        support = support.repeat_interleave(2, 0).repeat_interleave(2, 1)
        gram = (flat @ flat.transpose(1,2))*(support-1./FRAMES)
        self.inverse = torch.linalg.pinv(gram, rcond=1.e-10, hermitian=True)

    def split(self, correction):
        flat = correction.flatten(2).double()
        rhs = (flat[:,:,None]*self.vectors).sum(dim=-1)
        coefficients = (self.inverse @ rhs.flatten(1).unsqueeze(-1)).reshape(len(flat),FRAMES,2)
        projected = center((coefficients[:,:,:,None]*self.vectors).sum(dim=2))
        remainder = flat-projected
        error = (remainder[:,:,None]*self.vectors).sum(dim=-1).abs().max().item()
        scale = self.vectors.norm(dim=-1).max()*flat.norm(dim=-1).max()
        assert error <= 1.e-5*scale.item()+1.e-10
        fraction = projected.square().sum((1,2))/flat.square().sum((1,2)).clamp_min(1.e-15)
        return projected.reshape(self.shape).float(),remainder.reshape(self.shape).float(),fraction


def source_cases():
    registry=json.loads((R/f"{RIDGE}_verification.json").read_text())
    records=json.loads(PROTOCOL.read_text())["records"]
    known={row["file"]:row for split in ("train","development","test") for row in records[split]}
    for cohort in ("source_selection","development","historical"):
        yield cohort,[dict(known[file],start=origin) for file,origin in registry["starts"][cohort]]


@torch.inference_mode()
def score_batch(native, prior, weights, sequence, rows):
    h,y=sequence[:,:,:FRAMES].contiguous(),sequence[:,:,FRAMES:]
    raw,c,features,calls=trajectory_features(native,prior,h)
    assert calls==4*len(h)
    base=raw+c
    span=AmplitudeSpace(center(project(raw/UNIT,prior.low)),center(project(base/UNIT,prior.low)))
    proposals={arm:center(torch.cat((features["common"],features[TRAINED[arm]]),dim=-1))@weights[arm]
               for arm in ARMS}
    x=center(torch.cat((features["common"],features["decoder"]),dim=-1))
    proposals[MASK]=drop_early(x,weights["linear_decoder"])
    predictions={BASE:base}
    diagnostics=[]
    for arm,update in proposals.items():
        magnitude,direction,fraction=span.split(update)
        for name,val in ((arm,update),(f"{arm}_amplitude",magnitude),(f"{arm}_direction",direction)):
            predictions[name]=base+UNIT*reconstruction(val@prior.low.T)
        diagnostics.extend(dict(**row,arm=arm,amplitude_energy_fraction=fraction[j].item())
                           for j,row in enumerate(rows))
    records=[]
    for arm,value in predictions.items():
        m=measures(value,y)
        z=state_scores(value,y,prior.low)
        records.extend(dict(**row,arm=arm,**{k:v[j].item() for k,v in {**m,**z}.items()})
                       for j,row in enumerate(rows))
    return records,diagnostics,calls


def meta(cohort,cases):
    return [dict(dataset=cohort,file=r["file"],origin=r["start"],condition=r["re"],seed=0) for r in cases]


def run():
    source=R/f"{LINEAR}_verification.json"
    initial=json.loads(source.read_text())
    for arm in ARMS:
        assert initial["weights"][arm]==sha(checkpoint(arm,0,LINEAR))
    endpoint=R/f"{ENDPOINT}_verification.json"
    transfer=R/f"{ENDPOINT}_windows.csv.gz"
    assert sha(transfer)==json.loads(endpoint.read_text())["output"]
    original=R/f"{LINEAR}_windows.csv.gz"
    assert sha(original)==initial["output"]
    references=pd.concat((pd.read_csv(original),pd.read_csv(transfer)),ignore_index=True)
    references=references[references.arm.isin((BASE,"linear_decoder"))]
    weights={arm:torch.load(checkpoint(arm,0,LINEAR),map_location="cuda")["weight"] for arm in ARMS}
    native,prior=Native(),load_condition(BASE)
    data,diagnostics,source_calls,foil_calls=[],[],0,0
    for cohort,cases in source_cases():
        for rows in groups(cases,BATCH):
            scores,diag,used=score_batch(native,prior,weights,fields(rows,0,2*FRAMES),meta(cohort,rows))
            data.extend(scores)
            diagnostics.extend(diag)
            source_calls+=used
        print(cohort,len(cases),flush=True)
    first=json.loads((R/f"{FIRST}_verification.json").read_text())["input_digests"]
    later=json.loads((R/f"{ORIGINS}_verification.json").read_text())["inputs"]
    known={(file,0):value for file,value in first.items()}
    known.update({(r["file"],r["origin"]):{k:r[k] for k in ("prefix","future")} for r in later})
    for case in registered_cases():
        field=part(case,case["start"],2*FRAMES)
        assert dict(prefix=digest(field[:,:,:FRAMES]),future=digest(field[:,:,FRAMES:]))==known[(case["file"],case["start"])]
        scores,diag,used=score_batch(native,prior,weights,field,meta(case["dataset"],[case]))
        data.extend(scores)
        diagnostics.extend(diag)
        foil_calls+=used
    table=pd.DataFrame(data)
    identity=["dataset","file","origin","arm"]
    check=table[table.arm.isin((BASE,"linear_decoder"))].merge(references,on=identity,
                                                               suffixes=("_live","_previous"),validate="one_to_one")
    assert len(check)==2*len(table[["dataset","file","origin"]].drop_duplicates())
    for metric in ("mse","lag4"):
        np.testing.assert_allclose(check[f"{metric}_live"],check[f"{metric}_previous"],rtol=1.e-5,atol=1.e-11)
    table["role"]=np.where(table.dataset.isin(("source_selection","historical","development")),"source","foil")
    paths={n:R/f"{TAG}_{n}.csv.gz" for n in ("windows","diagnostics")}
    table.to_csv(paths["windows"],index=False)
    pd.DataFrame(diagnostics).to_csv(paths["diagnostics"],index=False)
    src=table.query('role == "source"').drop(columns="role")
    arc=table.query('role == "foil"').drop(columns="role")
    report=pd.concat((summarize(src,PAIRS),paired(arc,PAIRS,METRICS)),ignore_index=True)
    report.to_csv(R/f"{TAG}_paired.csv",index=False)
    (R/f"{TAG}_verification.json").write_text(json.dumps(
        dict(code=sha(Path(__file__)),backbone=sha(CHECKPOINT),protocol=sha(PROTOCOL),frames=FRAMES,
             source_fit=sha(source),foil_reference=sha(endpoint),source_calls=source_calls,foil_calls=foil_calls,
             output={name:sha(path) for name,path in paths.items()}),indent=2)+"\n")
    print(report.query('metric=="mse"').round(5).to_string(index=False))


if __name__=="__main__":
    run()
