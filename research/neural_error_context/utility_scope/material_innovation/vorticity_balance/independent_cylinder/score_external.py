"""Verify the issued forecasts, then score the still-sealed external PIV targets."""

from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
import torch

from acquire import fingerprint, save
from acquire_poitiers import CACHE, HERE, sha_file, write
from analyze_alignment import render
from issue_external import ISSUE, known_frame_bank, paths, validate_issue
from poitiers_panel import REGISTRATION, VELOCITY_RATIO, registration, velocity
from register_prospective_band import collisions, fingerprints
from run_innovations import read_json
from sampling_context.score_context import boot, gain

OUT = HERE / "scores"
TARGET = HERE / "target.json"
GZIP = {"method": "gzip", "mtime": 0}
KEYS = ("file", "group", "case", "origin", "actual_dt_s", "source_equivalent_dt_s")
METRICS = ("mse", "first", "early5", "late5", "dynamic", "mean_field", "lag1", "lag4")
DISPLAY = dict(native="Native DiPred", simple_refit="SimpleRes", strong_direct="Strong direct",
               fit_blend="Source-fitted mix", strict_full="Strict history", full="Full band")
ISSUED_FIELDS = ("x_sha256", "native_sha256", "has_collision")


def attach_labels(issued, registration, path):
    if TARGET.exists():
        receipt = read_json(TARGET)
        assert receipt["issue"] == sha_file(ISSUE) and receipt["labels"] == sha_file(path)
        return torch.load(path, map_location="cpu", weights_only=True), receipt
    assert not path.exists()
    index = pd.DataFrame(issued["rows"])
    assert all(k in index for k in ISSUED_FIELDS)
    known = known_frame_bank()
    new_content = defaultdict(set)
    outcomes, masks, notes = [], [], []
    for i, pair in enumerate(zip(registration["registered_runs"], issued["rows"])):
        expected, row = pair
        assert all(row[k] == v for k,v in expected.items())
        assert fingerprint(issued["x"][i]) == row["x_sha256"]
        file = registration["archive_identity"][row["case"]]["name"]
        x, m = velocity(CACHE/file, row, "target")
        cells = fingerprints(x*VELOCITY_RATIO)
        observed = fingerprints(issued["x"][i])
        earlier = {k: v for k, v in collisions(cells | observed, new_content).items() if k != row["file"]}
        old = collisions(cells, known)
        for h in cells | observed:
            new_content[h].add(row["file"])
        notes.append(dict(file=file, origin=row["origin"], target_m_s_sha256=fingerprint(x), mask_sha256=fingerprint(m),
                          target_valid_area=float(m.float().mean()), old_matches=old, other_new_matches=earlier,
                          excluded_content=bool(old or earlier or row["has_collision"])))
        outcomes.append(x)
        masks.append(m)
    assert len(outcomes) == len(issued["x"])
    record = dict(y=torch.stack(outcomes), mask=torch.stack(masks))
    save(record, path)
    receipt = dict(issue=sha_file(ISSUE), registration=sha_file(REGISTRATION), labels=sha_file(path),
                   measured_velocity_units="m/s", concrete_windows=len(outcomes), metadata_only_until_issue=True,
                   target_ledger=notes)
    write(TARGET, receipt)
    return record, receipt


def weighted_square(x, mask):
    return (x.square()*mask).sum((1, 2, 3, 4))/(2*mask.sum((1, 2, 3, 4)))


def measurements(rows, arm, seed, candidate, target, valid):
    e = (candidate-target).double()
    e_mean = e.mean(2, keepdim=True)
    persistent = valid.all(1)[:,None,None]
    assert persistent.sum(dim=(1,2,3,4)).min()>=1000
    same_cells = persistent.expand(-1,1,20,-1,-1)
    m = valid[:,None]
    lead_mse = (e.square()*m).sum((1,3,4))/(2*m.sum((1,3,4)))
    p = candidate.double()-candidate.double().mean(2,keepdim=True)
    y = target.double()-target.double().mean(2,keepdim=True)
    pn, yn = weighted_square(p,same_cells), weighted_square(y,same_cells)
    corr = (p*y*same_cells).sum((1,2,3,4))/(2*same_cells.sum((1,2,3,4))*(pn*yn).clamp_min(1e-28).sqrt())
    stats = torch.stack((weighted_square(e_mean,persistent), weighted_square(e-e_mean,same_cells),
                         weighted_square(e.diff(dim=2),same_cells[:,:,1:]),
                         weighted_square(e[:,:,4:]-e[:,:,:-4],same_cells[:,:,4:]), pn, yn, corr), dim=1)
    diagnostic = ("mean_field", "dynamic", "lag1", "lag4", "fluctuation", "target_fluctuation", "fluct_corr")
    result = []
    for index, record in enumerate(rows):
        fixed = {k:record[k] for k in KEYS}
        fixed.update(dict(zip(diagnostic, stats[index].tolist())))
        result.extend(dict(fixed, arm=arm, seed=int(seed), lead=lead,
                           seconds=lead*record["actual_dt_s"], mse=float(lead_mse[index,lead-1]),
                           area=float(valid[index,lead-1].float().mean())) for lead in range(1,21))
    return result


def factorial(v):
    return 100*((v[..., 1]-v[..., 0])-(v[..., 3]-v[..., 2]))/v[..., 2]


def compare(frame):
    ordinary = [("full", other) for other in sorted(set(frame.arm)-{"full"})]
    ordinary += [("rec_aligned", "rec_reflected"), ("par_aligned", "par_reflected"), ("rec_aligned", "par_aligned")]
    comparisons = []
    for seed, p in ((0,frame), *frame.groupby("seed")):
        for m in METRICS:
            t = p.groupby(["group","file","arm"])[m].mean().unstack("arm")
            for a,b in ordinary:
                table = t[[a,b]]
                comparisons.append(dict(seed=seed, metric=m, arm=a, reference=b,
                                        files_improved=int(table[a].lt(table[b]).sum()), **boot(table,gain)))
            cells = ["rec_aligned","rec_reflected","par_aligned","par_reflected"]
            summary = boot(t[cells],factorial)
            del summary["candidate_mse"], summary["reference_mse"]
            comparisons.append(dict(seed=seed,metric=m,arm="direction_recurrence_interaction",reference="parallel",
                                    files_improved=np.nan,**summary))
    return pd.DataFrame(comparisons)


def score():
    torch.set_num_threads(4)
    contract = registration()
    forecasts, labels = paths()
    proof = validate_issue(forecasts)
    issued = torch.load(forecasts,map_location="cpu",weights_only=False)
    target, attached = attach_labels(issued,contract,labels)
    assert target["y"].shape == issued["x"].shape
    OUT.mkdir(exist_ok=True)
    raw = []
    for s, states in issued["predictions"].items():
        for k, v in {**issued["shared"], **states}.items():
            raw.extend(measurements(issued["rows"],k,s,v,target["y"],target["mask"]))
    leads = pd.DataFrame(raw)
    assert len(leads) and not leads.duplicated(["file","origin","arm","seed","lead"]).any()
    assert leads.groupby(["file","origin","arm","seed"]).lead.nunique().eq(20).all()
    assert np.isfinite(leads[list(set(METRICS)-{"first","early5","late5"})].to_numpy()).all()
    leads.to_csv(OUT/"physical_leads.csv.gz",index=False,compression=GZIP)
    lead = leads.assign(first=leads.mse.where(leads.lead.eq(1)),early5=leads.mse.where(leads.lead.le(5)),
                         late5=leads.mse.where(leads.lead.ge(16)))
    key = ["group","file","arm","seed"]
    fields = ["fluctuation","target_fluctuation","fluct_corr"]
    files = lead.groupby(key)[list(METRICS)+fields].mean().reset_index()
    files.to_csv(OUT/"files.csv",index=False)
    summaries = [compare(files).assign(scope="registered")]
    drop = {r["file"] for r in attached["target_ledger"] if r["excluded_content"]}
    if len(drop) < proof["cases"]:
        summaries.append(compare(files[~files.file.isin(drop)]).assign(scope="content_unique"))
    pd.concat(summaries,ignore_index=True).to_csv(OUT/"paired.csv",index=False)
    means = lead.groupby(["file","arm","lead"]).mse.mean().groupby(level=["arm","lead"]).mean().reset_index()
    curve = means.pivot(index="lead",columns="arm",values="mse")
    curve.to_csv(OUT/"curves.csv")
    render(curve, DISPLAY, OUT/"poitiers")
    pngs = list(OUT.glob("*.png"))
    assert len(pngs) == 2 and all(Image.open(path).size == (1500,600) for path in pngs)
    write(OUT/"receipt.json",dict(code=sha_file(Path(__file__)),issue=sha_file(ISSUE),target=sha_file(TARGET),
          source="real external PIV pressure test under 0.036 equivalent seconds",native_denoises=proof["native_denoises"],
          records=proof["cases"], windows=proof["windows"], scores=len(leads), exact_content_excluded=sorted(drop),
          products={p.name:sha_file(p) for p in OUT.iterdir() if p.name!="receipt.json"}))


if __name__ == "__main__":
    score()
