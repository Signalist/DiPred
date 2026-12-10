"""Diagnose how stale correction subtraction changes the auxiliary target."""

import json
from pathlib import Path

import pandas as pd
import torch

from kinematics_data import device, digest
from revision_data import ARCHIVE, HERE, ROLES, load_roles
from revision_model import tile_average


@torch.inference_mode()
def main():
    device()
    pool,index,sources = load_roles(ROLES,("y","strong_state_history","ordinary_logit"))
    out = []
    for key,g in index.groupby(["role","domain","file"],sort=False):
        indices = g.sort_values("shift").index
        y,h,c = (pool[k][indices] for k in ("y","strong_state_history","ordinary_logit"))
        for j,shift in enumerate((4,8),1):
            n = 20-shift
            assert torch.equal(y[0,:,shift:],y[j,:,:n])
            e = y[j,:,:n]-h[j,:,:n]
            a = (c[0]-h[0])[:,shift:]
            b = (c[j]-h[j])[:,:n]
            d = b-a
            squared = e.square()
            stale = (e-a).square()
            fresh = (e-b).square()
            auxiliary = stale-fresh
            current = squared-fresh
            revision_at_history = squared-(e-d).square()
            overlap = 2*a*d
            assert (revision_at_history-auxiliary-overlap).abs().max() < 2e-6
            data = torch.stack((auxiliary,current,revision_at_history,overlap,squared,stale,fresh))
            left = tile_average(data.mean(1)[None]).squeeze(0).flatten(2).movedim(0,-1).tolist()
            r,domain,name = key
            for lead, row in enumerate(left,1):
                out.extend(dict(role=r,domain=domain,file=name,shift=shift,lead=lead,tile=t,target_g=g,
                                utility_current=u,utility_revision_at_history=v,stale_overlap=o,
                                risk_history=e,risk_stale=a,risk_current=b)
                           for t,(g,u,v,o,e,a,b) in enumerate(row))
    raw = pd.DataFrame(out)
    assert len(raw)==91392
    raw.to_csv(ARCHIVE/"target_alignment_tiles.csv.gz",index=False)
    files = []
    for (r,d,f,shift),p in raw.groupby(["role","domain","file","shift"]):
        positive = p.target_g.gt(0)
        current = p.utility_current.gt(0)
        rev = p.utility_revision_at_history.gt(0)
        files.append(dict(role=r,domain=d,file=f,shift=shift,
                          positive_auxiliary=float(positive.mean()),positive_current=float(current.mean()),
                          positive_revision_at_h=float(rev.mean()),
                          sign_match_current=float(positive.eq(current).mean()),
                          sign_match_revision_at_h=float(positive.eq(rev).mean()),
                          aux_positive_current_worse=float((positive&~current).sum()/max(positive.sum(),1)),
                          correlation_current=float(p.target_g.corr(p.utility_current)),
                          correlation_revision_at_h=float(p.target_g.corr(p.utility_revision_at_history)),
                          mean_g=p.target_g.mean(),mean_current=p.utility_current.mean(),
                          mean_revision_at_h=p.utility_revision_at_history.mean(),mean_stale_overlap=p.stale_overlap.mean()))
    files = pd.DataFrame(files)
    files.to_csv(ARCHIVE/"target_alignment_files.csv",index=False)
    pilots = pd.read_csv(HERE.parent/"staggered_issue/pair_inventory.csv")
    seen = set(zip(pilots.role,pilots.file))
    novel = files[[pair not in seen for pair in zip(files.role,files.file)]]
    stat = [f.drop(columns=["domain","file"]).groupby(["role","shift"]).mean().assign(scope=label)
            for label,f in (("all",files),("outside_pilot",novel))]
    pd.concat(stat).to_csv(ARCHIVE/"target_alignment_summary.csv")
    (ARCHIVE/"target_alignment_receipt.json").write_text(json.dumps(dict(
        code=digest(Path(__file__)),native_calls=0,files=102,tiles=len(raw),
        caches={k:v["cache_sha"] for k,v in sources.items()},explicit_offline_truth_only=True,
    ),indent=2)+"\n")
    print("Separated stale-field overlap from useful current corrections on 102 original files.")


if __name__=="__main__":
    main()
