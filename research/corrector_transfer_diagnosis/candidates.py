"""Verify historical candidate recipes and replay their original inference inputs."""
from types import SimpleNamespace

import torch

from research.corrector.run import sha
from research.corrector_incremental_factorial.core import load_head, step_row
from research.corrector_incremental_structure.fit import predict
from research.corrector_residual_feedback.model import base
from research.corrector_window_study.data import ROOT, read_json

from .protocol import ANCHORED, STEPS, certify


CONDITIONAL = ROOT/"results/corrector_conditional_history"
LEGACY = ("I0_EN","I0_TM2","IB_MSE","IB_EN","ID_MSE","ID_EN","ID_TM1","ID_TM2","ID_TM1_early")


def catalog(archive):
    snapshot,proof = certify(CONDITIONAL,("scores.csv","leads.csv","outer_fits.json"))
    legacy = read_json(CONDITIONAL/"FROZEN.json")["models"]
    anchored = read_json(ANCHORED/"artifact_audit.json")["checkpoints"]
    models = {name:dict(spec=record,kind="anchored",fixed=6000,archived_early=record["selected"]["step"],
                        eligible="shuffle" not in name)
              for name,record in archive["models"].items()}
    for name in (*LEGACY,"I0_MSE_500"):
        spec = legacy["I0_MSE"] if name=="I0_MSE_500" else legacy[name]
        fixed = 500 if name=="I0_MSE_500" else spec["final"]["step"]
        models[name] = dict(spec=spec,kind="legacy",fixed=fixed,archived_early=spec["selected"]["step"],
                            eligible=name!="I0_MSE_500")
    signed = {}
    for name,item in models.items():
        spec = item["spec"]
        archive_digests = anchored if item["kind"]=="anchored" else proof["checkpoints"]
        rows = ([step_row(spec,item["fixed"])] if name=="I0_MSE_500" else spec["training"])
        item["steps"] = [r["step"] for r in rows if r["step"] in STEPS]
        for row in rows:
            key = spec["directory"]+"/"+row["checkpoint"]
            assert row["sha256"] == archive_digests[key] == sha(ROOT/key), key
            signed[key] = row["sha256"]
    return models,dict(legacy=snapshot,checkpoints=signed)


def candidate_output(study,view,item,step,basis):
    spec = item["spec"]
    net = load_head(spec,step_row(spec,step),basis,view.target.device).eval().requires_grad_(False)
    cfg = spec["config"]["model"]
    if item["kind"]=="legacy":
        data = view.data
        features = SimpleNamespace(data=data,base=base(data.x,data.p,study.norm),current=view.s3.float(),
            historical=view.historical.float(),true=view.true,target=view.target,scale=spec["config"]["scale"])
    else:
        features = SimpleNamespace(**vars(view))
        features.scale = spec["config"]["scale"]
    return predict(net,features,cfg)


def baseline_outputs(view):
    return {"Native":torch.zeros_like(view.current),"S3":view.s3,"B":view.current}
