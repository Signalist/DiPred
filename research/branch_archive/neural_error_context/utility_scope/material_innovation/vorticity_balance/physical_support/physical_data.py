"""Bind both previously used cylinder archives with their own fixed strong centres."""
from types import SimpleNamespace

import torch

from acquire import fingerprint
from episode_data import Support
from fit_smoother import actual_clock, targets
from issue_centres import CHOICES, load_centres, observed
from physical_inputs import ARMS, choices
from ridge_data import REFS, identity, verify_unique


def pair_indices(rows):
    lookup={(r["file"],int(r["boundary"]),int(r["rate"])):i for i,r in enumerate(rows)}
    return [(i,lookup[f,b,2]) for (f,b,r),i in lookup.items() if r==1]


@torch.no_grad()
def load():
    panels,proof={},{}
    helper=Support()
    digests=[]
    checks={}
    for domain in CHOICES:
        obs,_=observed(domain)
        previous=load_centres(domain)
        rows=obs["rows"]
        assert rows==previous["rows"] and previous["observations"]==[fingerprint(x) for x in obs["x"]]
        x=obs["x"]
        y,receipt=targets(domain)
        actual_clock(x,y,rows)
        digests.append(verify_unique(x,y,rows))
        rates=torch.tensor([r["rate"] for r in rows],device="cuda")
        x=x.cuda()
        b=obs["shared"]["native"].cuda()
        h=previous["anchor"].cuda()
        p=torch.stack([a["strict_full"] for a in obs["pred"].values()]).mean(0).cuda()
        if domain=="measured":
            base=h+previous["mean_native"].cuda()
            zero=h+previous["mean_history"].cuda()
        else:
            base=p
            zero=p
            h=p
        chunks=[choices(x[j:j+8].contiguous(),h[j:j+8],p[j:j+8],b[j:j+8],rates[j:j+8],helper) for j in range(0,len(x),8)]
        groups={k:tuple(torch.cat([chunk[k][i] for chunk in chunks]) for i in range(5)) for k in ARMS}
        pairs=pair_indices(rows)
        left,right=zip(*pairs)
        i,j=list(left),list(right)
        equal=[]
        for feat in groups["physical"][1:4]:
            equal.append((feat[i]-feat[j]).abs().max().item())
        assert max(equal)<2e-6, (domain,equal)
        for a,b in zip(groups["physical"][1:4],groups["frame"][1:4]):
            assert torch.equal(a[j],b[j])
        assert torch.equal(groups["motion"][1],groups["physical"][1])
        assert torch.equal(groups["mistimed"][2],groups["physical"][2])
        checks[domain]=dict(exact_common_pairs=len(pairs),max_support_difference=equal,
                           nominal_support_fast_residual_difference=(groups["frame"][2][i]-groups["physical"][2][i]).square().mean().sqrt().item())
        reference={k:obs["shared"][k].cpu() for k in REFS}
        for arm in ("fit_blend","full","strict_full"):
            reference[arm]=torch.stack([a[arm] for a in obs["pred"].values()]).mean(0).cpu()
        reference.update(frozen_base=base.cpu(),zero_base=zero.cpu(),historical_dynamic_base=h.cpu())
        metadata=[dict(r,case=str(r["group"]),actual_dt_s=float(r["dt"]),source_equivalent_dt_s=float(r["dt"])) for r in rows]
        panels[domain]=SimpleNamespace(rows=metadata,base=base,zero=zero,y=y.cuda(),inputs=groups,refs=reference,pairs=pairs)
        proof[domain]=dict(label_receipt=receipt,windows=len(rows),originals=len({r["file"] for r in rows}))
    assert not set(digests[0])&set(digests[1])
    assert [identity(r) for r in panels["measured"].rows]==[identity(r) for r in panels["numerical"].rows]
    return panels,proof,checks
