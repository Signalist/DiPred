"""Reserve numerical-cylinder trajectories from source metadata before model selection."""
import hashlib
import json
import os
from pathlib import Path
from .common import HERE, ROOT, write, sha


def main():
    archive=Path(os.environ.get("PIV_ARCHIVE",ROOT.parents[1]/"OLD/DATASET-5PDE"))/"cylinder/hf_dataset"
    files=set()
    for role in ("train","val","test"):
        files.update(r["sim_id"] for r in json.loads((archive/f"{role}_index_numerical.json").read_text()))
    hist=ROOT.parent/"DiPred-TS/.cache/error-context-deps/research/transferable_residuals"
    used=set()
    checks={}
    for p in sorted(hist.glob("*_cache.json")):
        rows=json.loads(p.read_text())["records"]
        used.update(r["file"] for r in rows if "cylinder" in r.get("domain",""))
        checks[p.name]=sha(p)
    ranked=sorted(files-used,key=lambda x:hashlib.sha256(("CL-obs-2026:"+x).encode()).hexdigest())
    if len(ranked)<8: raise RuntimeError((len(files),len(ranked)))
    write(HERE/"reservation.json",dict(files=ranked[:8],origins=[570,788],stride=4,dt=.02,
          archive_geometry="cylinder",modality="numerical",considered=len(files),eligible=len(ranked),
          historical_scored_manifests=checks,policy="IDs absent from enumerated scored cache manifests. The historical metadata registries already name the entire cylinder pool. Unknown unregistered use; this is a prospectively locked panel within a known geometry."))


if __name__=="__main__": main()
