"""Verify independent full-motion issuance for all additional seeds and held originals."""

import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from audit_generator_support import raw_inputs
from fit_dynamic import setup
from fit_phase import save, trusted
from innovation_assay import long_rows, measures
from issue_generator_support import conditions, read
from replicate_motion import HERE, KEYS, MATCHED, OOF, OUT, SEEDS
from stage_refinement_fields import filestamp
from strong_measured import measured, packet


def run():
    setup()
    torch.set_num_threads(4)
    main=trusted(OUT,"leads.csv.gz")
    assert main["code"]==filestamp(HERE/"replicate_motion.py") and main["protocol"]==filestamp(HERE/"MOTION_PROTOCOL.md")
    count=0
    for path in OUT.rglob("receipt.json"):
        for name in json.loads(path.read_text()).get("products",{}):
            trusted(path.parent,name)
            count+=int(Path(name).suffix==".pt")
    assert count==144
    origin=trusted(OOF,"nested_groups.csv")
    cache=Path(os.environ.get("DIPRED_CONTROLLED_TRANSFER_CACHE","/tmp/dipred-controlled-transfer-v1"))
    file=cache/origin["pack"]
    assert filestamp(file)==main["reference_data"]==origin["pack_sha256"] and origin["no_stored_future_targets"]
    bank=torch.load(file,map_location="cpu",weights_only=True)
    dataset=measured()
    leads=[]
    for j,fold in enumerate(bank["folds"]):
        p=packet(fold["outer"],fold["outer_issue"],dataset[fold["scope"]])
        v,anchor=conditions(MATCHED/str(j)/"auxiliaries"/"outer",raw_inputs(p),"cuda")
        physical=anchor["strong"].cpu()
        valid=torch.ones_like(p.target[:,:1])
        for k in SEEDS:
            w=OUT/str(j)/str(k)/"full_motion"/"step384.pt"
            forecast=read(w,"motion","strong",v,anchor,"cuda")
            m=measures(p.target,forecast,valid,physical,forecast-physical)
            leads.append(long_rows(p.meta,k,fold["scope"],"full_motion",m))
    replay=pd.concat(leads,ignore_index=True)
    old=pd.read_csv(OUT/"leads.csv.gz",low_memory=False).query('arm=="full_motion" and checkpoint==384')
    joined=old.merge(replay,on=KEYS,validate="one_to_one")
    assert len(joined)==len(replay)==len(old)==5760
    np.testing.assert_allclose(joined.mse_x,joined.mse_y,atol=1e-9,rtol=4e-6)
    out=HERE/"motion_audit"
    out.mkdir(exist_ok=True)
    save(out,code=filestamp(__file__),inference=filestamp(HERE/"issue_generator_support.py"),
         real_predictions=len(joined),checkpoints=count,max_replay_delta=float((joined.mse_x-joined.mse_y).abs().max()),
         source=main["reference_data"],new_native_denoises=0,new_confirmation_opened=0)
    print("Motion three-seed real replay",len(joined),float((joined.mse_x-joined.mse_y).abs().max()),flush=True)


if __name__=="__main__":
    run()
