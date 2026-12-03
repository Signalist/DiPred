"""Open the confirmation cohort only after freezing the candidate and decoder experiment."""
import io
import json
import tarfile
import numpy as np
import pandas as pd
import torch
from research.corrector_baseline_recovery.crossfit_corrector import BlockResidualCorrector
from research.corrector_simple_baseline.model import network
from research.diffusion_ts.data import load_simple
from research.residual_20to20.run import error
from research.residual_20to20.data import digest
from research.structured_residual.core import Native
from .data import OUT, CFG, CACHE, ROOT, base_data, confirm, ids_for, subset, train_data
from .metrics import rows
from .model import build,delta
from .history import old
from .stages import StageCNN,signals,inputs

REF=OUT.parent/"references"


def load_fit(path):
    state=torch.load(path,map_location="cuda")
    kind=state.get("kind","flat")
    model=build(kind)
    model.load_state_dict(state["model"])
    return model,kind,state["mean"],state["scale"]


def ref_delta(method, h, b, native):
    if method in ("Block","XP"):
        name="rescrct_block" if method=="Block" else "additive_XP"
        state=torch.load(REF/f"{name}.pt",map_location="cuda")
        head=BlockResidualCorrector().cuda() if method=="Block" else network("cuda")
        head.load_state_dict(state["model"])
        x,p=(h-native.mean)/native.std,(b-native.mean)/native.std
        out=head(x,p)
        return (out-p if method=="Block" else out)*state["summary"]["gain"]*native.std
    s=torch.load(REF/"simple_fit_42_best.pt",map_location="cuda")
    head=network("cuda")
    head.load_state_dict({k[8:]:v for k,v in s["model"].items() if k.startswith("encoder.")})
    return head((h-native.mean)/native.std,(b-native.mean)/native.std)*.02


@torch.no_grad()
def main():
    lock=json.loads((OUT/"lock.json").read_text())
    extended=json.loads((OUT/"extended-lock.json").read_text())
    extended_name=extended["design"]
    assert all(digest(OUT/f"extended-{extended_name}-{s}.pt")==v for s,v in extended["weights"].items())
    stage=json.loads((OUT/"stage-lock.json").read_text())
    assert all(digest(OUT/p)==v for p,v in stage["weights"].items())
    win=lock["winner"]
    assert lock["protocol_sha256"]==digest(OUT.parent/"protocol.json")
    assert all(digest(OUT/f"{win}-{s}.pt")==v for s,v in lock["weights"].items())
    native=Native()
    full,val=train_data()
    direct=base_data("assessment")
    held=confirm()
    roles={"fit":subset(full,ids_for(full,"sparse")),"selection":val,"development":direct,"confirmation":held}
    audit=[]
    with tarfile.open(ROOT/"research/residual_20to20/results/raw_scores.tar.gz") as arch:
        reference=np.load(io.BytesIO(arch.extractfile("mse.npz").read()))
    raw=[]
    for role,(h,b,y,meta) in roles.items():
        if role=="development":
            n=(b-y).square().mean((-1,-2)).transpose(1,2).cpu().numpy()
            np.testing.assert_array_equal(n,reference["Native"])
        g=signals(h,b)
        for seed in CFG["seeds"]:
            model,mean,scale,checksum=load_simple(seed,"cuda")
            if role=="development":
                actual=error(model,h,b,y,mean,scale)
                np.testing.assert_array_equal(actual,reference[f"{seed}/C0"])
                audit.append(dict(seed=seed,sha256=checksum,bitwise_elements=actual.size))
            methods={"C0":(model,"flat",mean,scale),"selected":load_fit(OUT/f"{win}-{seed}.pt"),
                     "norm_early":load_fit(OUT/f"flat.norm.sparse-{seed}.pt"),
                     "physical_900":load_fit(CACHE/f"flat.phys.sparse-{seed}-last.pt"),
                     "extended":load_fit(OUT/f"extended-{extended_name}-{seed}.pt"),
                     "DY600":load_fit(REF/f"DY-600-{seed}.pt")}
            if role=="development":
                m,mu,sd=old(seed)
                methods["rollout_C0"]=(m,"flat",mu,sd)
            if role in ("fit","selection") and seed==42:
                for arm in CFG["pilot"]:
                    if arm.endswith(("sparse","dense")):
                        methods[arm]=load_fit(OUT/f"{arm}-{seed}.pt")
            for name,(model,kind,mean,scale) in methods.items():
                d=torch.cat([delta(model,kind,x,p,mean,scale) for x,p in zip(h.split(12),b.split(12))])
                raw.append(rows(meta,y-b,d,seed=seed,method=name,role=role))
            for label in ("copy","stage"):
                s=torch.load(OUT/f"stage-{label}-{seed}.pt",map_location="cuda")
                net=StageCNN().cuda().to(memory_format=torch.channels_last_3d)
                net.load_state_dict(s["model"])
                xs=inputs(h,b,g,s["mean"],s["scale"],s["gm"],s["gs"])
                source=xs[2] if label=="stage" else xs[1]
                d=torch.cat([net(x,p,z) for x,p,z in zip(xs[0].split(12),xs[1].split(12),source.split(12))])
                raw.append(rows(meta,y-b,d,seed=seed,method="decoder_"+label,role=role))
        if role in ("development","confirmation"):
            for name in (("Block","XP","state_simple") if role=="development" else ("state_simple",)):
                d=ref_delta(name,h,b,native)
                raw.append(rows(meta,y-b,d,seed=42,method=name,role=role))
        print(role,len(meta),flush=True)
    pd.concat(raw).to_csv(OUT/"direct-windows.csv.gz",index=False)
    pd.DataFrame(audit).to_csv(OUT/"current-replay.csv",index=False)


if __name__=="__main__":
    main()
