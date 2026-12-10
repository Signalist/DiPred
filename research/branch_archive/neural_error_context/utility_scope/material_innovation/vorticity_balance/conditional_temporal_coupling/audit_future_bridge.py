"""Diagnose direction transfer with isolated true-first and true-previous references."""

from pathlib import Path

import pandas as pd
import torch
from torch.nn import functional as F

from acquire import CACHE
from acquire_poitiers import sha_file,write
from build_direct_oof import OUT as DIRECT,data_source,fold_data
from fit_measured_scope import OUT as SOURCES
from fit_operator import predict,restore
from local_context_operator import pool
from prequential_covariance import fit
from run_innovations import read_json
from score_coverage import compare
from score_grouped import grouped_bounds

ROOT = Path(__file__).resolve().parent
OUT = ROOT/"future_bridge"
MODES = ("aligned","reflected","persistence","fixed")
INIT = ("legal_first","true_first","true_previous")


@torch.no_grad()
def candidate(e,legal,truth):
    # No fitted future data enters this operator.
    _,_,a,_,w = fit(e[:,:,4:].double())
    reflect = w.new_tensor([[1,-1],[-1,1]])
    operators = {
        "aligned":a@w.transpose(-1,-2)@torch.linalg.inv(a),
        "reflected":a@(w*reflect).transpose(-1,-2)@torch.linalg.inv(a),
    }
    goal = pool(truth).double().permute(0,3,4,2,1)
    start = pool(legal).double().permute(0,3,4,2,1)[...,0,:].unsqueeze(-1)
    result = {}
    for case in INIT:
        for mode in MODES:
            v = start if case=="legal_first" else goal[...,0,:].unsqueeze(-1)
            collected = []
            for k in range(1,20):
                if case=="true_previous":
                    v = goal[...,k-1,:].unsqueeze(-1)
                if mode in operators:
                    v = operators[mode]@v
                elif mode=="fixed":
                    v = torch.zeros_like(v)
                collected.append(v.squeeze(-1).permute(0,3,1,2))
            low = torch.stack(collected,dim=2).float()
            result[case,mode] = F.interpolate(low,size=(19,32,64),mode="trilinear",align_corners=True).cpu()
    return result


def run():
    p,groups,data = data_source()
    source = SOURCES/"42"
    binding = read_json(source/"receipt.json")
    bank = read_json(DIRECT/"receipt.json")
    pkg = CACHE/bank["pack"]
    assert sha_file(pkg)==bank["pack_sha256"] and bank["no_stored_future_targets"]
    cached = torch.load(pkg,map_location="cpu",weights_only=True)
    rows = []
    for f,g in enumerate(groups):
        _,_,legal,_,scope = fold_data(p,g,f)
        row_keys = ["file","group","boundary","rate"]
        assert legal["rows"][row_keys].to_dict("records")==cached["folds"][f]["outer"]
        d = cached["folds"][f]["outer_issue"]
        path = source/f"{f}/expanded_signed"
        assert sha_file(path/"receipt.json")==binding["fits"][f"{f}/expanded_signed"]
        prediction = predict(restore(path,480),legal,list(range(len(d))),"solve_aligned")
        first = (prediction-d)[:,:,:1].cuda()
        truth = legal["y"].cpu()-d
        fields = candidate(legal["features"][1],first,truth.cuda())
        for (cond,method),after in fields.items():
            results = (truth[:,:,1:]-after).square().mean(dim=(1,3,4)).tolist()
            for y,series in zip(legal["rows"].to_dict("records"),results):
                rows.extend(dict(scope=scope,condition=cond,method=method,lead=j,file=y["file"],
                                 group=y["group"],boundary=y["boundary"],rate=y["rate"],mse=m)
                            for j,m in enumerate(series,2))
    OUT.mkdir(exist_ok=True)
    physical = OUT/"physical_leads_2_20.csv.gz"
    df = pd.DataFrame(rows)
    key = ["scope","condition","method","file","boundary","rate"]
    assert not df.duplicated(key+["lead"]).any() and df.groupby(key).lead.nunique().eq(19).all()
    df.to_csv(physical,index=False,compression="gzip")
    output = []
    for (scope,condition),group in df.groupby(["scope","condition"]):
        for begin,end in ((2,5),(6,20),(2,20)):
            local = group[group.lead.between(begin,end)]
            q = local.assign(domain=scope,clock=local.rate,label=local.method).groupby(
                 ["domain","group","file","clock","label"],as_index=False).mse.mean()
            for ref in MODES[1:]:
                bounds,n = grouped_bounds(q,"mse","aligned",ref)
                for cell in compare(q,"mse","aligned",ref):
                    if cell["domain"]!="macro":
                        k = cell["rate"]
                        output.append(dict(condition=condition,lead_start=begin,lead_end=end,
                                           arm="aligned",reference=ref,groups=n,
                                           group_lo=bounds[0,k],group_hi=bounds[1,k],**cell))
    scored = pd.DataFrame(output)
    summary = OUT/"paired.csv"
    scored.to_csv(summary,index=False)
    write(OUT/"receipt.json",dict(code=sha_file(__file__),protocol=sha_file(ROOT/"FUTURE_BRIDGE_PROTOCOL.md"),
          archive=data,legal_initialization=sha_file(source/"receipt.json"),direct=sha_file(DIRECT/"receipt.json"),
          open_true_future_modes=["true_first","true_previous"],new_native_denoises=0,
          new_confirmation_opened=0,products={f.name:sha_file(f) for f in (physical,summary)}))
    print(scored.query("rate==0&lead_start==2&lead_end==20")[
        ["domain","condition","reference","effect_pct","file_lo","file_hi"]].round(5).to_string(index=False))


if __name__=="__main__":
    run()
