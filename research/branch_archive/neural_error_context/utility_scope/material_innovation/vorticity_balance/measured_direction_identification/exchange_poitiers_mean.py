"""Diagnose the fixed ridge comparison by exchanging forecast window means."""

from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import torch

from acquire_poitiers import CACHE, sha_file, write
from fit_coverage import records
from fit_measured_activity import OUT as FIRST, restore
from fit_measured_scope import SEEDS, with_columns
from measured_activity import predict
from poitiers_panel import VELOCITY_RATIO
from replay_activity import build_features
from replay_poitiers import ARCHIVE, FOLD
from replicate_activity import OUT as REPLICATED, transform
from run_innovations import read_json
from sampling_context.score_context import boot, gain
from score_components import checked
from score_external import GZIP
from train_prefix import configure

ROOT = Path(__file__).resolve().parent
OUT = ROOT/"mean_exchange"


@torch.no_grad()
def run():
    configure()
    OUT.mkdir(exist_ok=True)
    reg, issue, target = (ARCHIVE/key for key in ("registration.json","issue.json","target.json"))
    cache = CACHE/f"{sha_file(reg)[:20]}-issued.pt"
    assert read_json(issue)["issued_tensor"]==sha_file(cache) and not read_json(issue)["labels_read"]
    raw = torch.load(cache,map_location="cpu",weights_only=False)
    assert "y" not in raw
    ridge = raw["shared"]["ordinary_ridge"]
    design,rates = build_features(raw)
    design["rows"] = pd.DataFrame(dict(rate=rates.cpu().numpy()))
    speed = checked(FIRST,"fit_activity.csv").set_index("fold").loc[FOLD,["fast","slow"]].tolist()
    scale = design["c"].new_tensor(speed)
    data = transform(design,scale,"scale_signed")
    lineage, predictions = {}, []
    for seed in SEEDS:
        source = FIRST if seed==42 else REPLICATED/str(seed)
        key = f"{FOLD}/scale_signed"
        branch = source/key
        lineage[str(seed)] = sha_file(branch/"receipt.json")
        assert lineage[str(seed)]==read_json(source/"receipt.json")["fits"][key]
        result = predict(restore(branch,480),data)/VELOCITY_RATIO
        shift = result.mean(dim=2,keepdim=True)-ridge.mean(dim=2,keepdim=True)
        outputs = dict(ordinary_ridge=ridge,scale_signed=result,
                       ridge_mean_scale_dynamic=result-shift,scale_mean_ridge_dynamic=ridge+shift)
        predictions.extend((seed,k,p) for k,p in outputs.items())
    freeze = OUT/"definition.json"
    ident = dict(code=sha_file(__file__),activity_features=sha_file(ROOT/"replay_activity.py"),fits=lineage,
                 issue=sha_file(issue),target=sha_file(target),protocol=sha_file(ROOT/"MEAN_EXCHANGE_PROTOCOL.md"))
    if not freeze.exists():
        write(freeze,ident)
    assert read_json(freeze)==ident
    truth = CACHE/f"{sha_file(reg)[:20]}-labels.pt"
    auth = read_json(target)
    assert auth["issue"]==sha_file(issue) and auth["labels"]==sha_file(truth)
    assert all(not r["excluded_content"] for r in auth["target_ledger"])
    labels = torch.load(truth,map_location="cpu",weights_only=True)
    keep = labels["mask"]
    common = keep.all(dim=1,keepdim=True).expand_as(keep).contiguous()
    assert common.sum(dim=(-1,-2)).min()>0
    rows = []
    for scope,mask in (("available",keep),("complete_twenty",common)):
        batch = SimpleNamespace(rows=raw["rows"],target=labels["y"],mask=mask)
        for seed,arm,result in predictions:
            rows.extend(dict(x,scope=scope) for x in records(batch,result,"poitiers_measured",arm,0,seed))
    results = with_columns(pd.DataFrame(rows))
    paths = (OUT/"physical_leads.csv.gz",OUT/"paired.csv")
    results.to_csv(paths[0],index=False,compression=GZIP)
    pairs = []
    for scope,table in results.groupby("scope"):
        for metric in ("mse","dynamic","mean_field","first","early5","late5","lag1","lag4"):
            pooled = table.groupby(["group","file","arm"])[metric].mean().unstack("arm")
            for a in ("scale_signed","ridge_mean_scale_dynamic","scale_mean_ridge_dynamic"):
                pairs.append(dict(scope=scope,arm=a,reference="ordinary_ridge",metric=metric,
                                  **boot(pooled[[a,"ordinary_ridge"]],gain)))
    q = pd.DataFrame(pairs)
    q.to_csv(paths[1],index=False)
    write(OUT/"receipt.json",dict(definition=sha_file(freeze),new_native_denoises=0,
          new_confirmation_opened=0,products={p.name:sha_file(p) for p in paths}))
    print(q[q.metric.isin(("mse","dynamic","mean_field"))][["scope","arm","metric","effect_pct","file_lo","file_hi"]]
          .round(5).to_string(index=False))


if __name__=="__main__":
    run()
