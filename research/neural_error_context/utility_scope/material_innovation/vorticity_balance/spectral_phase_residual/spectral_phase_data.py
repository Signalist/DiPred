"""Load the verified same-condition archives and only their frozen strong fields."""
from types import SimpleNamespace

import torch

from acquire import fingerprint
from fit_smoother import actual_clock, targets
from issue_centres import CHOICES,load_centres,observed
from ridge_data import REFS,identity,verify_unique


@torch.no_grad()
def load():
    panels,notes,trace={}, {}, []
    for domain in CHOICES:
        feed,path=observed(domain)
        recorded=load_centres(domain)
        assert recorded["rows"]==feed["rows"] and recorded["observations"]==[fingerprint(x) for x in feed["x"]]
        rows=feed["rows"]
        y,note=targets(domain)
        actual_clock(feed["x"],y,rows)
        trace.append(verify_unique(feed["x"],y,rows))
        fields={a:feed["shared"][a] for a in REFS}
        for arm in ("full","strict_full","fit_blend"):
            fields[arm]=torch.stack([p[arm] for p in feed["pred"].values()]).mean(0)
        if domain=="measured":
            base=recorded["anchor"]+recorded["mean_native"]
            pure=recorded["anchor"]+recorded["mean_history"]
            h=recorded["anchor"]
        else:
            pure=base=h=fields["strict_full"]
        fields.update(frozen_base=base,zero_base=pure)
        data=[dict(r,case=str(r["group"]),actual_dt_s=float(r["dt"]),source_equivalent_dt_s=float(r["dt"])) for r in rows]
        panels[domain]=SimpleNamespace(rows=data,target=y.cuda(),x=feed["x"].cuda(),base=base.cuda(),pure=pure.cuda(),
                   history=h.cuda(),native=fields["native"].cuda(),proxy=fields["strict_full"].cuda(),
                   carrier=fields["strong_state_history"].cuda(),refs=fields)
        notes[domain]=dict(windows=len(rows),originals=len({x["file"] for x in rows}),target_receipt=note)
    assert not set(trace[0])&set(trace[1])
    assert [identity(x) for x in panels["measured"].rows]==[identity(x) for x in panels["numerical"].rows]
    return panels,notes
