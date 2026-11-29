"""Compare fixed weights across complete current and historical reference chains."""
from statistics import mean
from types import SimpleNamespace

import numpy as np
import torch

from research.corrector_anchored_history.diagnostics import fields
from research.corrector_anchored_history.references import materialize_norm
from research.corrector_incremental_factorial.core import load_head
from research.corrector_incremental_structure.fit import predict
from research.corrector_residual_feedback.model import base
from research.corrector_residual_optimization.fit import track_weights
from research.corrector_simple_baseline.fit import table
from research.corrector_window_study.data import read_json, tensor_sha

from .metrics import grouped, means_with_optional, measures
from .protocol import OUT


@torch.inference_mode()
def reference_matrix(study,views,models,archive,basis):
    rows = []
    groups = {ref:{arm:models[f"{arm}_EN_{ref}"]["head"] for arm in ("A0","AE0")} for ref in ("ref0","ref1")}
    groups["mixed"] = {arm:archive["models"][f"{arm}_EN"] for arm in ("A0","AE0","AE1")}
    for source,recipes in groups.items():
        if source=="mixed":
            config = {"normalizer":archive["normalization"],"scale":archive["scale"]}
        else:
            config = read_json(OUT/f"reference_inputs_{source}.json")
        for destination,view in views.items():
            norm = materialize_norm(config["normalizer"],view.target)
            norm = {key:value.float() for key,value in norm.items()}
            controlled = SimpleNamespace(**vars(view))
            controlled.base = base(view.data.x,view.data.p,norm)
            controlled.scale = config["scale"]
            forecasts, signatures = {},{}
            for arm,recipe in recipes.items():
                row = recipe["final"]
                net = load_head(recipe,row,basis,view.target.device).eval().requires_grad_(False)
                assert all(not p.requires_grad for p in net.parameters())
                recipe_cfg = recipe["config"]["model"]
                forecasts[arm] = predict(net,controlled,recipe_cfg)
                signatures[arm] = row["sha256"]
                if destination=="full":
                    altered = SimpleNamespace(**vars(controlled))
                    altered.target = controlled.target.roll(1,0)
                    assert torch.equal(forecasts[arm],predict(net,altered,recipe_cfg))
            for arm,prediction in forecasts.items():
                physical = measures(view,prediction,forecasts["A0"],basis,study.norm["std"],"development",arm,"fixed",
                                    axes=("window","lead","channel","lead_channel"))
                rows.extend(dict(r,train_reference=source,evaluation_reference=destination,
                                 head_sha256=signatures[arm],matched=source==destination) for r in physical)
    keys = ("train_reference","evaluation_reference","arm","head_sha256","matched","axis","lead","channel")
    whole = means_with_optional(rows,keys)
    tracks = means_with_optional(rows,(*keys,"trajectory","re"))
    table(OUT/"reference_switch_matrix.csv",whole)
    table(OUT/"reference_switch_trajectories.csv",tracks)
    cells = { (r["train_reference"],r["evaluation_reference"],r["arm"]):r for r in whole if r["axis"]=="window" }
    contrasts = []
    for source in groups:
        matched = source if source in views else "full"
        for destination in views:
            if destination==matched:
                continue
            for arm in groups[source]:
                a,b=(cells[source,key,arm] for key in (matched,destination))
                pair = {(r["trajectory"],r["evaluation_reference"]):r for r in tracks if r["train_reference"]==source
                        and r["arm"]==arm and r["axis"]=="window" and r["evaluation_reference"] in (matched,destination)}
                identities = sorted({key[0] for key in pair})
                sample = np.random.default_rng(42).integers(len(identities),size=(10000,len(identities)))
                detail={}
                for metric in ("G_B","G_H"):
                    differences=np.array([pair[tr,matched][metric]-pair[tr,destination][metric] for tr in identities])
                    lo,hi=np.percentile(differences[sample].mean(1),(2.5,97.5))
                    detail.update({metric+"_difference":float(differences.mean()),metric+"_lower":float(lo),metric+"_upper":float(hi)})
                contrasts.append(dict(train_reference=source,arm=arm,baseline_reference=matched,switched_reference=destination,
                                      baseline_mse=a["mse"],switched_mse=b["mse"],absolute_mse_change=b["mse"]-a["mse"],
                                      relative_mse_change=100*(b["mse"]/a["mse"]-1),
                                      G_B_percentage_points=a["B_pct"]-b["B_pct"],G_H_percentage_points=a["A0_pct"]-b["A0_pct"],**detail))
    table(OUT/"reference_switch_contrasts.csv",contrasts)
    return contrasts


@torch.inference_mode()
def reference_distribution(views,basis):
    rows = []
    for reference,view in views.items():
        old = fields(view)
        physical = dict(S3=view.s3,I0=view.current-view.s3,E0=view.target-view.s3,E1=view.target-view.current,
                        previous_E0=old["E0"],previous_E1=old["E1"],previous_S3=view.historical,previous_I0=view.past_i0,
                        S3_change=view.s3-view.historical,I0_change=view.current-view.s3-view.past_i0)
        full = views["full"]
        physical.update(S3_delta_full=view.s3-full.s3,I0_delta_full=(view.current-view.s3)-(full.current-full.s3),
                        past_S3_delta_full=view.historical-full.historical,past_I0_delta_full=view.past_i0-full.past_i0)
        w = track_weights(view.data)
        for label,tensor in physical.items():
            bands = (tensor.movedim(2,-1)@basis.to(tensor)).movedim(-1,2)
            for axis,value in (("lead",tensor),("mode",bands)):
                energy = value.square().mean((3,4))
                score = (energy*w[:,None,None]).sum(0)
                quantiles = energy.sqrt().quantile(energy.new_tensor([.1,.5,.9]),dim=0)
                for channel,c in enumerate(("u","v")):
                    for position in range(20):
                        lo,mid,hi = quantiles[:,channel,position].tolist()
                        rows.append(dict(reference=reference,field=label,axis=axis,channel=c,index=position+1,
                                         energy=float(score[channel,position]),rms=float(score[channel,position].sqrt()),
                                         window_rms_p10=lo,window_rms_p50=mid,window_rms_p90=hi,tensor_sha256=tensor_sha(tensor) if position==0 else ""))
    table(OUT/"reference_distribution.csv",rows)
