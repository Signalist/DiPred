"""Score frozen shared states on the already opened Poitiers facility."""
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
from PIL import Image
import torch

from acquire_poitiers import CACHE, sha_file, write
from analyze_alignment import render
from factor_state import ARMS
from fit_coverage import records
from fit_episode import infer
from fit_factor import ROOT, load_factor, predict
from fit_horizon_state import save_receipt
from fit_measured_scope import with_columns
from issue_factor import FactorIssuer
from issue_source_anchors import reference_batch
from poitiers_panel import VELOCITY_RATIO
from replay_hidden_poitiers import ARCHIVE, OUT as CAPTURES, capture, get_observed
from run_innovations import read_json
from sampling_context.score_context import boot,gain
from score_components import checked
from score_external import GZIP
from train_prefix import configure

OUT = ROOT/"facility"
ROLES = ("mixed","measured")
BASES = ("native","simple_refit","fixed_motion","ordinary_ridge","joint_by_rate_lead","recurrent_seed_960")
LABELS = dict(native="Native",simple_refit="SimpleRes",joint_by_rate_lead="Previous learned combination",
              measured_anchor="Frozen measured reference",mixed_anchor="Frozen mixed reference",
              measured_canonical_signed="Measured canonical state",mixed_canonical_signed="Mixed canonical state")


@torch.no_grad()
def issue(raw,packet,tag,identity):
    x = raw["x"].cuda().contiguous()
    b = raw["shared"]["native"].to(x)*VELOCITY_RATIO
    h = torch.stack([q["strict_full"] for q in raw["predictions"].values()]).mean(0).to(x)*VELOCITY_RATIO
    u = raw["shared"]["strong_state_history"].to(x)*VELOCITY_RATIO
    systems = {k:FactorIssuer(0,42,k,"canonical_signed") for k in ROLES}
    c = torch.cat([reference_batch(a,2,k,l,v,[systems["mixed"].pure])[0][:,0]
                   for a,k,l,v in zip(x.split(8),b.split(8),h.split(8),u.split(8))]).to(x)
    meta = pd.DataFrame(raw["rows"]).assign(rate=2)
    panel = systems["mixed"].bind(x,2,(b,h,c),meta)
    weights, results = {},{}
    for role,engine in systems.items():
        data = engine.inputs(panel,packet)
        anchor = data.anchor.cpu()
        results[f"{role}_anchor"] = anchor/VELOCITY_RATIO
        correction = infer(engine.net,data.forecast,"direct_moment").cpu()
        results[f"{role}_episode_direct"] = (anchor+correction)/VELOCITY_RATIO
        weights[role] = engine.forecast_weights.copy()
        root = ROOT/"factor"/f"{role}_42"
        for arm in ARMS:
            p = root/"0"/arm
            assert sha_file(p/"receipt.json")==read_json(root/"receipt.json")["fits"][f"0/{arm}"]
            model = engine.factor if arm=="canonical_signed" else load_factor(p,480)
            value = predict(model,data,arm)[0]
            results[f"{role}_{arm}"] = (anchor+value)/VELOCITY_RATIO
            weights[role][arm] = sha_file(p/"step480.pt")
    location = CACHE/f"{tag}-paired-physical-factor-42-f0-issued.pt"
    temp = location.with_suffix(".partial")
    torch.save(results,temp)
    temp.replace(location)
    write(OUT/"issue.json",dict(code=sha_file(__file__),archived_issuance=identity,freeze=sha_file(location),
                                forecasts=location.name,weights=weights,actual_dt_s=.10,effective_source_dt_s=.04,
                                fold=0,seed=42,windows=len(x),future_values_read=0,cached_native_stages=4))
    return results


def run():
    torch.backends.cuda.matmul.allow_tf32=False
    raw, tag, identity = get_observed()
    assert (CAPTURES/"capture.json").is_file()  # This path only permits the registered original trajectory.
    slots = capture(raw,tag,identity)
    packet = tuple(slots[k].cuda().float() for k in ("clean","hidden"))
    OUT.mkdir(exist_ok=True)
    issued = issue(raw,packet,tag,identity)
    target = ARCHIVE/"target.json"
    info = read_json(target)
    values = CACHE/f"{tag}-labels.pt"
    assert info["issue"]==identity and info["labels"]==sha_file(values)
    assert all(not x["excluded_content"] for x in info["target_ledger"])
    truth = torch.load(values,map_location="cpu",weights_only=True)
    modelled = SimpleNamespace(rows=raw["rows"],target=truth["y"],mask=truth["mask"])
    rows = [dict(r,scope="poitiers_previously_used") for arm,v in issued.items()
            for r in records(modelled,v,"poitiers_measured",arm,0,42)]
    earlier = checked(CAPTURES,"physical_leads.csv.gz").query("arm in @BASES")
    table = pd.concat([with_columns(pd.DataFrame(rows)),earlier],ignore_index=True)
    key = ["file","origin","arm","seed"]
    assert not table.duplicated(key+["lead"]).any() and table.groupby(key).lead.nunique().eq(20).all()
    table.to_csv(OUT/"physical_leads.csv.gz",index=False,compression=GZIP)
    rows = []
    for metric in ("mse","dynamic","mean_field","lag1","lag4","first","early5","late5"):
        by = table.groupby(["group","file","arm","seed"])[metric].mean().groupby(level=[0,1,2]).mean().unstack()
        for arm in (f"{role}_canonical_signed" for role in ROLES):
            for ref in (c for c in by.columns if c!=arm):
                rows.append(dict(arm=arm,reference=ref,metric=metric,**boot(by[[arm,ref]],gain)))
    report = pd.DataFrame(rows)
    report.to_csv(OUT/"paired.csv",index=False)
    grouped = table[table.arm.isin(LABELS)].groupby(["file","arm","lead","seed"]).mse.mean()
    curve = grouped.groupby(level=[0,1,2]).mean().groupby(level=[1,2]).mean().unstack("arm")
    assert curve.index.tolist()==list(range(1,21))
    curve.to_csv(OUT/"curves.csv")
    render(curve,LABELS,OUT/"poitiers")
    assert all(Image.open(p).size==(1500,600) for p in OUT.glob("*.png"))
    save_receipt(OUT,"receipt.json",code=sha_file(__file__),data_target=sha_file(target),
                 cached_native=sha_file(CAPTURES/"capture.json"),new_native_denoises=0,new_confirmation_opened=0,
                 previous_development=True)
    print(report.query("metric=='mse'").round(5).to_string(index=False),flush=True)


if __name__=="__main__":
    configure()
    run()
