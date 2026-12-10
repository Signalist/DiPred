"""Validate rank matching, physical clock pairing, and measured-only transfer lineage."""

import json

from PIL import Image
import numpy as np
import pandas as pd
import torch

from calibration_data import held_archive
from fit_phase import trusted
from innovation_assay import OUT, READERS, exact_pairs
from innovation_packets import HERE, numeric_inputs, numeric_targets
from piv_bridge import loaded_bridge
from phase_removed_geometry import ARMS
from run_phase import SEEDS
from stage_refinement_fields import filestamp


def receipts(directory):
    records=list(directory.rglob("receipt.json"))
    for entry in records:
        r=json.loads(entry.read_text())
        assert not r["new_native_denoises"] and not r["new_confirmation_opened"]
        for f,s in r["products"].items():
            assert filestamp(entry.parent/f)==s
    return records


def run():
    torch.set_num_threads(4)
    scopes={}
    held=held_archive()
    m,_,physical,_,_=loaded_bridge(0)
    for name,count in (("measured_original",32),("measured_expanded",16)):
        idx=np.flatnonzero(m.panel.eq(name))
        exact_pairs(m.iloc[idx].reset_index(drop=True),held[2]["x"][idx],physical[idx].cpu(),count)
        scopes[name]=count
    p,info,_=numeric_inputs()
    labels,_=numeric_targets()
    exact_pairs(info,p["x"],labels["y"],26)
    scopes["numeric"]=26
    n=receipts(OUT)
    assert len(n)==21
    sizes={}
    for s in SEEDS:
        for j in range(4):
            p=OUT/str(s)/str(j)
            note=trusted(p,"leads.csv.gz")
            assert note["code"]==filestamp(HERE/"innovation_assay.py")
            assert not set(note["source_groups"])&set(note["held_groups"])
            obj=torch.load(p/"fit.pt",map_location="cpu",weights_only=True)
            assert set(obj)==set(READERS)
            q=pd.read_csv(p/"leads.csv.gz")
            sizes[s]=sizes.get(s,0)+note["held"]
            assert len(q)==note["held"]*20*(1+len(READERS))
            assert q.groupby(["file","origin","rate","arm"]).lead.nunique().eq(20).all()
            o=pd.read_csv(p/"oracle.csv.gz")
            ranks=o.pivot(index=["input_sha256","lead"],columns="arm",values="rank")
            assert (ranks[list(ARMS)].nunique(axis=1)==1).all()
            assert (o.oracle_mse<=o.reference+1e-9).all()
    assert sizes=={s:96 for s in SEEDS}
    for scope,nw,pinfo in (("numeric",52,"all_four_measured_fits"),("poitiers",35,"expanded_measured_fit")):
        root=OUT/scope
        issue=json.loads((root/"receipt.json").read_text())
        scored=trusted(root/"score","leads.csv.gz")
        assert not issue["targets_opened"] and issue["pinfo"]==pinfo
        assert scored["issue"]==filestamp(root/"receipt.json")
        p=pd.read_csv(root/"score"/"leads.csv.gz")
        assert len(p)==nw*len(SEEDS)*20*(1+len(READERS))
        assert p.groupby(["file","origin","rate","seed","arm"]).lead.nunique().eq(20).all()
    q=pd.read_csv(OUT/"figures"/"curves.csv")
    assert q.groupby(["scope","rate","arm"]).lead.nunique().eq(20).all()
    images=list((OUT/"figures").glob("*.png"))
    assert len(images)==7 and all(Image.open(x).size==(1500,600) for x in images)
    stamp=dict(registered_numeric_windows=52,old_masked_windows=35,held_measured_per_seed=96,seeds=list(SEEDS),
               exact_clock_pairs=scopes,rank=2,trained_linear_heads=12*len(READERS),lead_figures=len(images),
               receipts_checked=len(n),new_native_denoises=0,new_confirmation_opened=0,
               scripts={f:filestamp(HERE/f) for f in ("phase_removed_geometry.py","innovation_packets.py",
                         "innovation_assay.py","score_innovation_assay.py","verify_innovation_assay.py")})
    (HERE/"verification.json").write_text(json.dumps(stamp,indent=2,sort_keys=True)+"\n")
    print(json.dumps(stamp,sort_keys=True),flush=True)


if __name__=="__main__":
    run()
