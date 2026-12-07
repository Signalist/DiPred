"""Evaluate the known measured mean anchor on the expanded measured panel."""
from types import SimpleNamespace

import pandas as pd
import torch

from acquire import CACHE as DEV_CACHE, save
from acquire_poitiers import sha_file, write
from condition_issue import directions, native_defaults
from fit_coverage import records
from issue_centres import means
from issue_history_response import PureHistory
from run_innovations import read_json
from score_coverage import compare
from score_external import GZIP
from score_grouped import grouped_bounds
from train_prefix import configure
from utility_data import ROOT, EXT, banks

OUT = ROOT / "known_anchor"


@torch.inference_mode()
def run(p, engine, proxy):
    rows = p["rows"]
    refs = p["refs"]
    h = refs["strong_state_history"]
    b = refs["native"]
    forecasts = {}
    for rate, g in rows.groupby("rate"):
        ids = g.index.tolist()
        for start in range(0, len(ids), 2):
            s = ids[start:start+2]
            x = p["x"][s]
            x = x.contiguous()
            wide = proxy[s].cuda()
            prior = h[s]
            center = engine.point(x, prior, wide, int(rate))
            secant = engine.secant(x, int(rate), directions(x, engine.path.helper)["aligned"])
            R = [{"rate": int(rate)} for _ in s]
            u1, u0 = means((x, b[s], R), center, wide, prior, secant, engine.fold, engine.path.helper)
            for j, key in enumerate(s):
                forecasts[key] = torch.stack((center[j] + u1[j], center[j] + u0[j])).cpu()
    y = torch.stack([forecasts[i] for i in range(len(rows))], dim=1)
    assert y.shape == (2, len(rows), 2, 20, 32, 64) and torch.isfinite(y).all()
    return y


def main():
    configure()
    native_defaults()
    torch.set_num_threads(4)
    OUT.mkdir(exist_ok=True)
    all_, proof, _ = banks()
    issued = read_json(EXT / "issued.json")
    p = DEV_CACHE / issued["path"]
    assert sha_file(p) == issued["tensor"]
    values = torch.load(p, map_location="cpu", weights_only=False)["pred"]
    proxy = torch.stack([values[f"strict_full/{s}"] for s in (42, 7, 109)]).mean(0)
    panel = all_["expanded"]
    engine = PureHistory(0)
    pair = run(panel, engine, proxy)
    assert engine.path.native is None and engine.path.center.issue.native is None
    assert all(not m.source.spatial.engine.steps for m in engine.path.strict)
    draft = OUT / "issue.json"
    cache = DEV_CACHE / ("piv-strong-anchors-" + proof["expanded_issue"][:16] + ".pt")
    save({"measured_mean": pair[0], "measured_zero_mean": pair[1]}, cache)
    write(draft, dict(code=sha_file(__file__), archive=proof, fold=0, cache=cache.name, tensor=sha_file(cache),
                      native_reused_only=True, new_native_denoises=0, future_values_entering_issuer=0))
    refs = {**panel["refs"], "measured_mean": pair[0], "measured_zero_mean": pair[1]}
    rows = [dict(v, case=str(v["group"]), actual_dt_s=v["dt"], source_equivalent_dt_s=v["dt"])
            for v in panel["rows"].to_dict("records")]
    target = panel["y"].cpu()
    info = SimpleNamespace(rows=rows, target=target, mask=torch.ones_like(target[:, 0], dtype=torch.bool))
    scores = pd.DataFrame([v for a, field in refs.items() for v in records(info, field.cpu(), "known_anchor", a, 0, 42)])
    identity = ["file", "boundary", "rate", "arm"]
    assert not scores.duplicated(identity + ["lead"]).any() and scores.groupby(identity).lead.nunique().eq(20).all()
    scores.to_csv(OUT / "physical_leads.csv.gz", index=False, compression=GZIP)
    f = scores.assign(clock=scores.rate, label=scores.arm).groupby(["domain", "file", "group", "clock", "label"], as_index=False).mse.mean()
    table = []
    for arm in ("measured_mean", "measured_zero_mean"):
        for r in ("ordinary_ridge", "strong_state_history", "full", "strict_full"):
            ci, n = grouped_bounds(f, "mse", arm, r)
            for q in compare(f, "mse", arm, r):
                if q["domain"] == "macro":
                    continue
                j = q["rate"]
                table.append(dict(arm=arm, reference=r, groups=n, group_lo=ci[0, j], group_hi=ci[1, j], **q))
    final = pd.DataFrame(table)
    final.to_csv(OUT / "paired.csv", index=False)
    write(OUT / "receipt.json", dict(code=sha_file(__file__), issue=sha_file(draft), new_native_denoises=0,
          products={p.name: sha_file(p) for p in OUT.iterdir() if p.name != "receipt.json"}))
    print(final.query("rate==0")[["arm", "reference", "effect_pct","group_lo","group_hi","candidate_mse","reference_mse"]]
          .round(8).to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
