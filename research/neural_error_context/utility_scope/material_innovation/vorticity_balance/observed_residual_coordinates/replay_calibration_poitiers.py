"""Use source-held calibration, locked before evaluation, on existing Poitiers issues."""

from types import SimpleNamespace

import pandas as pd
import torch

from acquire_poitiers import CACHE, sha_file, write
from analyze_alignment import render
from fit_calibration_controls import ROOT as CALIBRATION, SEEDS
from fit_coverage import records
from fit_horizon_state import save_receipt
from fit_measured_scope import with_columns
from fit_residual_coordinates import ROOT
from issue_observed_coordinates import ObservedCoordinateIssuer
from issue_source_anchors import reference_batch
from poitiers_panel import VELOCITY_RATIO
from replay_hidden_poitiers import ARCHIVE, OUT as HIDDEN, capture, get_observed
from run_innovations import read_json
from sampling_context.score_context import boot, gain
from score_components import checked
from score_external import GZIP
from train_prefix import configure

MODES = {"observed_coords": "calibrated_observed", "shifted_coords": "calibrated_shifted"}


@torch.inference_mode()
def create(raw, identity, tag, frame, out):
    calibration = CALIBRATION / "fit"
    coeff = checked(calibration, "source_coefficients.csv")
    engine = ObservedCoordinateIssuer(0, 42, "coordinate", "observed_coords", 480, 960)
    x = raw["x"].cuda().contiguous()
    b = raw["shared"]["native"].to(x)*VELOCITY_RATIO
    h = torch.stack([p["strict_full"] for p in raw["predictions"].values()]).mean(0).to(x)*VELOCITY_RATIO
    u = raw["shared"]["strong_state_history"].to(x)*VELOCITY_RATIO
    center = torch.cat([
        reference_batch(q, 2, i, j, k, [engine.pure])[0][:,0]
        for q,i,j,k in zip(x.split(8), b.split(8), h.split(8), u.split(8))
    ]).to(x)
    packet = tuple(frame[k].to(x) for k in ("clean", "hidden"))
    panel = engine.bind(x, 2, (b,h,center), pd.DataFrame(raw["rows"]).assign(rate=2))
    inputs = engine.prepare_bundle(panel, packet)
    values, proof = [], {}
    for seed in SEEDS:
        engine.seed = seed
        for mode, arm in MODES.items():
            engine.select("coordinate", mode, 480, 960)
            z = engine.respond(inputs)
            raw = coeff.loc[coeff["fold"].eq(0) & coeff.rate.eq(2) & coeff.arm.eq(arm), "alpha"]
            assert len(raw)==1
            y = inputs.anchor + float(raw.iloc[0])*z
            values.append((seed, arm, y.cpu()/VELOCITY_RATIO))
            proof[f"{seed}/{arm}"] = engine.forecast_weights[mode]
    cache = CACHE / f"{tag}-observed-coordinate-calibration.pt"
    temp = cache.with_suffix(".partial")
    torch.save(values,temp)
    temp.replace(cache)
    write(out / "issue.json", dict(code=sha_file(__file__), source=identity, weights=proof,
                                   coefficient=sha_file(calibration/"source_coefficients.csv"),
                                   forecast_cache=cache.name, tensor=sha_file(cache), future_labels_read=0,
                                   source_equivalent_dt_s=.04, actual_dt_s=.10))
    return values


def run():
    raw,tag,identity = get_observed()
    assert (HIDDEN/"capture.json").is_file()
    frame = capture(raw,tag,identity)
    out = CALIBRATION / "facility"
    out.mkdir(exist_ok=True,parents=True)
    prediction = create(raw,identity,tag,frame,out)
    target = ARCHIVE/"target.json"
    proof = read_json(target)
    label = CACHE/f"{tag}-labels.pt"
    assert sha_file(label)==proof["labels"] and proof["issue"]==identity
    assert not any(x["excluded_content"] for x in proof["target_ledger"])
    y = torch.load(label,map_location="cpu",weights_only=True)
    view = SimpleNamespace(rows=raw["rows"],target=y["y"],mask=y["mask"])
    own = [dict(r,scope="poitiers_previously_used") for seed,arm,field in prediction
           for r in records(view,field,"poitiers_measured",arm,0,seed)]
    previous = ROOT/"facility/poitiers"
    old = checked(previous,"physical_leads.csv.gz")
    other = ("source_inverse","native_neural","source_lead_blend","joint_by_rate_lead","native")
    q = pd.concat((with_columns(pd.DataFrame(own)),old[old.arm.isin(other)]),ignore_index=True)
    key=["scope","file","origin","rate","seed","arm"]
    assert not q.duplicated(key+["lead"]).any() and q.groupby(key).lead.nunique().eq(20).all()
    q.to_csv(out/"physical_leads.csv.gz",index=False,compression=GZIP)
    tables=[]
    for m in ("mse","first","early5","late5","mean_field","dynamic","lag1","lag4"):
        by_file = q.groupby(["group","file","arm","seed"])[m].mean().groupby(level=[0,1,2]).mean().unstack()
        for name in MODES.values():
            for ref in sorted(set(by_file)-{name}):
                tables.append(dict(arm=name,reference=ref,metric=m,**boot(by_file[[name,ref]],gain)))
    stats=pd.DataFrame(tables)
    stats.to_csv(out/"paired.csv",index=False)
    names=dict(native="Native DiPred",source_inverse="Frozen inverse MSE",joint_by_rate_lead="Strong learned combination",
               calibrated_observed="Calibrated observed",calibrated_shifted="Calibrated shifted")
    a=q[q.arm.isin(names)].groupby(["file","arm","lead","seed"]).mse.mean().groupby(level=[0,1,2]).mean()
    series=a.groupby(level=[1,2]).mean().unstack("arm")
    assert series.index.tolist()==list(range(1,21))
    render(series,names,out/"poitiers")
    series.to_csv(out/"curves.csv")
    save_receipt(out,"receipt.json",code=sha_file(__file__),labels=sha_file(target),prior=sha_file(previous/"receipt.json"),
                 new_native_denoises=0,new_confirmation_opened=0)
    print(stats.query("metric=='mse'")[["arm","reference","effect_pct","file_lo","file_hi"]].round(6).to_string(index=False),
          flush=True)


if __name__=="__main__":
    configure()
    torch.backends.cuda.matmul.allow_tf32=False
    run()
