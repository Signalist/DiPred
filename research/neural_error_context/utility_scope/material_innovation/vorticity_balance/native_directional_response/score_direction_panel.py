"""Compare legal response directions against frozen strong forecasts and matched clues."""

from pathlib import Path

import numpy as np
import pandas as pd
import torch

from acquire_poitiers import sha_file
from audit_direction import directional_ratio, time_derivative
from data_band import MatchedWindows
from fit_dictionary import BASIS, COVERAGE, EXPERTS, batches
from fit_horizon_state import save_receipt, verify
from fit_measured_scope import with_columns
from fit_medium_transfer import records
from fit_predictor_span import project
from hidden_cache import HiddenArchive, tensor_keys
from issue_direction_panel import KEYS, NAMES, OUT as ISSUED, ROOT, TAG, accepted
from physical_scores import fit_scores
from ridge_data import FOLDS
from score_actual_transfer import anchor_parity
from score_components import checked
from score_dictionary import NAMES as PLOT_NAMES, curves
from score_external import GZIP
from score_medium import METRICS, phases
from score_supervised import later_only
from train_prefix import configure

OUT = ROOT / "direction_scores"
BEFORE = ROOT.parent / "broad_mixture_measured_coverage" / "phase_coherence"
ANCHOR = "issued_experts"
SPACES = ("field", "span_free")
KEYS_WITH_FOLD = ["fold", *KEYS]
DIMS = (1, 2, 3, 4)


def equal_amplitude(direction, amplitude):
    rms = direction.double().square().mean(DIMS, keepdim=True).sqrt()
    assert rms.min() > 1e-12
    return direction * (amplitude / rms)


def oracle_delta(error, direction, mode):
    axis = DIMS if mode == "window" else (1, 3, 4)
    factor = directional_ratio(error.double(), direction, axis)
    return direction * factor


def contrasts():
    rows = set()
    fields = ("fixed", "window", "lead")
    for space in SPACES:
        for mode in fields:
            for arm in NAMES:
                method = f"{space}_{arm}_{mode}"
                rows.add((method, ANCHOR))
                if arm != "full_response":
                    rows.add((f"{space}_full_response_{mode}", method))
                if arm not in ("cross_block", "full_response"):
                    rows.add((f"{space}_cross_block_{mode}", method))
    return sorted(rows)


def signed_rows(panel, fold, name, delta, error):
    meta = panel.data["rows"][KEYS].reset_index(drop=True)
    leads = meta.loc[meta.index.repeat(20)].reset_index(drop=True)
    leads["lead"] = np.tile(np.arange(1, 21), len(meta))
    r = error.double()
    d = delta.double()
    def values(x):
        return x.mean((1, 3, 4)).flatten().cpu().numpy()
    return leads.assign(fold=fold, arm=name, scope=panel.scope, mse_reference=values(r.square()),
                        dot=values(r*d), direction_energy=values(d.square()),
                        candidate_mse=values((r-d).square()))


def score_panel(rows, signed, panel, item, p, directions, fold):
    risk = panel.data["y"]-p
    amplitude = .1*time_derivative(p).double().square().mean(DIMS,keepdim=True).sqrt()
    d = item.base.fine.data
    records(rows,panel,fold,ANCHOR,0,42,p.cpu())
    records(rows,panel,fold,"native",0,42,panel.data["refs"]["native"].cpu())
    records(rows,panel,fold,"simple_refit",0,42,panel.references["simple_refit"].cpu())
    for name, direction in directions.items():
        span_free = project(direction, d.direction, d.native-d.centers[:,1])
        for scope, vector in (("field", direction),("span_free", span_free)):
            action = equal_amplitude(vector, amplitude)
            torch.testing.assert_close(action.square().mean(DIMS),amplitude.flatten().square(),
                                       rtol=3e-6,atol=1e-16)
            fixed = f"{scope}_{name}_fixed"
            records(rows,panel,fold,fixed,0,42,(p+action).float().cpu())
            signed.append(signed_rows(panel,fold,fixed,action,risk))
            for mode in ("window","lead"):
                trial = (p+oracle_delta(risk,action,mode)).float()
                records(rows,panel,fold,f"{scope}_{name}_{mode}",0,42,trial.cpu())


def summarize(impacts):
    fields = ["mse_reference","dot","direction_energy","candidate_mse"]
    tables = []
    for label,s in (("full",impacts),("first",impacts[impacts.lead.eq(1)]),
                    ("early5",impacts[impacts.lead.le(5)]),("late5",impacts[impacts.lead.ge(16)])):
        before = s.groupby(["arm","rate","file"])[fields].mean().reset_index()
        combined = pd.concat((before, s.groupby(["arm","file"])[fields].mean().reset_index().assign(rate=0)))
        data = combined.groupby(["arm","rate"])[fields].mean()
        data["alignment_cosine"] = data["dot"]/np.sqrt(data.mse_reference*data.direction_energy)
        data["direction_gain_pct"] = 100*(1-data.candidate_mse/data.mse_reference)
        tables.append(data.reset_index().assign(region=label))
    return pd.concat(tables,ignore_index=True)


@torch.inference_mode()
def run():
    banked, roster, issue = accepted()
    if (OUT/"receipt.json").is_file():
        final = verify(OUT)
        assert final["issue"] == sha_file(ISSUED/"receipt.json")
        assert final["code"] == sha_file(__file__)
        return
    # This is the first call in either stage that is allowed to expose observed future targets.
    bank, archive = MatchedWindows(), HiddenArchive()
    coverage,basis,experts = map(verify,(COVERAGE,BASIS,EXPERTS))
    raw, signed = [],[]
    locations = roster.reset_index().set_index(KEYS_WITH_FOLD)
    assert locations.index.is_unique
    assert roster.content_unique.all() and issue["scope"] == TAG
    for fold in range(len(FOLDS)):
        _,_,_,panels = batches(bank,archive,fold,coverage,basis,experts)
        panel, item, p = next(q for q in panels if q[0].scope==TAG)
        keys = panel.data["rows"].assign(fold=fold)[KEYS_WITH_FOLD]
        positions = locations.loc[pd.MultiIndex.from_frame(keys)]
        indices = positions["index"].to_list()
        assert positions.past_sha256.to_list() == tensor_keys(panel.data["x"])
        torch.testing.assert_close(banked["native"][indices].to(p),panel.data["refs"]["native"].to(p),
                                   rtol=2e-5,atol=2e-6)
        score_panel(raw,signed,panel,item,p,{k:banked[k][indices].to(p) for k in NAMES},fold)
        print(f"Fold {fold} matched signed directions scored on {len(indices)} measured windows",flush=True)
    raw = with_columns(pd.DataFrame(raw))
    expected = checked(BEFORE,"physical_leads.csv.gz")
    anchor_parity(raw,expected,ANCHOR,ANCHOR)
    impact = pd.concat(signed,ignore_index=True)
    np.testing.assert_allclose(impact.candidate_mse,impact.mse_reference-2*impact["dot"]+impact.direction_energy,
                               rtol=3e-8,atol=3e-11)
    pairs = contrasts()
    later = later_only(raw,pairs)
    later = later[later.checkpoint.eq(later.checkpoint.min())].assign(checkpoint=0)
    compared = pd.concat((fit_scores(raw,pairs,[0]),later),ignore_index=True)
    OUT.mkdir(exist_ok=True)
    raw.to_csv(OUT/"physical_leads.csv.gz",index=False,compression=GZIP)
    impact.to_csv(OUT/"signed_by_lead.csv.gz",index=False,compression=GZIP)
    summarize(impact).to_csv(OUT/"signed_summary.csv",index=False)
    compared.to_csv(OUT/"paired.csv",index=False)
    data = phases(raw)
    data.to_csv(OUT/"file_scores.csv",index=False)
    data.groupby(["scope","rate","arm"])[list(METRICS)].mean().to_csv(OUT/"absolute_scores.csv")
    shown = {ANCHOR,"native","simple_refit", "span_free_full_response_fixed", "span_free_cross_block_fixed",
             "span_free_stage_change_fixed", "span_free_probe_fixed"}
    PLOT_NAMES.update(span_free_full_response_fixed="Full denoiser response",span_free_cross_block_fixed="Cross-block response",
                      span_free_stage_change_fixed="Stage difference",span_free_probe_fixed="Untransformed seed probe")
    curves(raw,OUT,0,shown)
    save_receipt(OUT,"receipt.json",code=sha_file(Path(__file__)),criteria=sha_file(ROOT/"DIRECTION_SCORE.md"),
                 issue=sha_file(ISSUED/"receipt.json"),anchors=sha_file(EXPERTS/"receipt.json"),
                 anchor_replay=sha_file(BEFORE/"receipt.json"),data=bank.provenance,
                 references=sorted(shown),amplitude_in_time_derivative_rms=.1,new_native_denoises=0,
                 new_confirmation_opened=0,oracle_only=["window","lead"])
    print(compared.query("rate==0 and view=='full' and metric=='mse' and reference==@ANCHOR")
          [["arm","effect_pct","group_lo","group_hi"]].round(5).to_string(index=False),flush=True)


if __name__ == "__main__":
    configure()
    torch.backends.cuda.matmul.allow_tf32 = False
    run()
