"""Select velocity-blind archive records for a later single-path DiPred confirmation."""
import json

from flow import PROTOCOL
from long_piv.io_data import id_key, inventory
from .data import ROOT

DEST=ROOT/"results/single_diffusion_archive.json"


def design():
    old=json.loads((ROOT.parent/"long_piv/results/freeze.json").read_text())
    names=[old["cohorts"]["foil"],json.loads((ROOT.parent/"conditional_rollout/results/roles.json").read_text())["new_foil"],
           json.loads((ROOT/"results/foil_archive_records.json").read_text())["records"]]
    excluded={r["file"] for study in names for r in study}
    native=json.loads(PROTOCOL.read_text())["records"]
    native_re={r["re"] for group in native.values() for r in group}
    candidates={}
    for file,item in inventory("foil").items():
        re,angle=id_key(file)
        stride=round(.02/item["dt"])
        if (file in excluded or min(abs(re-s) for s in native_re)<100 or stride<1 or
            abs(stride*item["dt"]-.02)>1e-6 or stride*(20+960-1)>=item["dims"][0]):
            continue
        candidates.setdefault(re,[]).append(dict(file=file,re=re,angle=angle,start=0,stride=stride,**item))
    selected=[]
    for i,re in enumerate(sorted(candidates)):
        target=5*((i+2)%5)
        selected.append(min(candidates[re],key=lambda r:(abs(r["angle"]-target),r["angle"],r["file"])))
    if not selected:
        raise ValueError("no eligible physical records")
    obj=dict(records=selected,excluded_files=sorted(excluded),source_revision=old["realpde_hf_revision"],
             horizon=960,physical_timestep=.02,resolution=[32,64],
             rule="One eligible still-unlisted file per Re. Cycle target angles 10,15,20,0,5; tie-break by smaller angle, then filename. Exclude original NACA Re within 100 and all files appearing in the three preceding named foil panels.",
             history="Selected using Arrow file identifiers, dimensions and time coordinates only. Reynolds groups may be shared with historical panels. Public data can have other uses. No assertion of new Reynolds groups.")
    with DEST.open("x") as f:
        json.dump(obj,f,indent=2)
        f.write("\n")
    print(len(selected),"records",len(excluded),"prior files excluded",flush=True)


if __name__=="__main__":
    design()
