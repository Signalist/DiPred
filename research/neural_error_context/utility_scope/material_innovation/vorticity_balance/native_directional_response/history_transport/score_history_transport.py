"""Assess signed forward transport after the forecast direction archive is sealed."""

from pathlib import Path

import numpy as np
import pandas as pd
import torch

from acquire_poitiers import sha_file
from data_band import MatchedWindows
from fit_dictionary import BASIS,COVERAGE,EXPERTS,batches
from fit_horizon_state import save_receipt,verify
from fit_measured_scope import with_columns
from hidden_cache import HiddenArchive,tensor_keys
from issue_direction_panel import TAG
from issue_history_transport import ARMS,ISSUED,ROOT,verify_stage
from physical_scores import fit_scores
from ridge_data import FOLDS
from score_actual_transfer import anchor_parity
from score_components import checked
from score_dictionary import NAMES as PLOT_NAMES,curves
from score_direction_panel import ANCHOR,KEYS_WITH_FOLD,OUT as RESPONSE,SPACES,score_panel,summarize
from score_external import GZIP
from score_medium import METRICS,phases
from score_supervised import later_only
from train_prefix import configure

OUT = ROOT / "scores"


def pairs():
    result = []
    for s in SPACES:
        for mode in ("fixed","window","lead"):
            labels = [f"{s}_{a}_{mode}" for a in ARMS]
            result.extend((a,ANCHOR) for a in labels)
            result.extend((labels[0],a) for a in (*labels[1:],f"{s}_probe_{mode}",f"{s}_full_response_{mode}"))
    return result


@torch.inference_mode()
def run():
    vectors,roster,issued = verify_stage()
    assert not issued["smoke"]
    before = checked(RESPONSE,"physical_leads.csv.gz")
    registered = roster.reset_index().set_index(KEYS_WITH_FOLD)
    assert registered.index.is_unique and roster.content_unique.all()
    output,diagnostics = [],[]
    bank,archive = MatchedWindows(),HiddenArchive()
    coverage,basis,experts = map(verify,(COVERAGE,BASIS,EXPERTS))
    for fold in range(len(FOLDS)):
        _,_,_,held = batches(bank,archive,fold,coverage,basis,experts)
        panel,item,p = next(q for q in held if q[0].scope==TAG)
        keys = panel.data["rows"].assign(fold=fold)[KEYS_WITH_FOLD]
        where = registered.loc[pd.MultiIndex.from_frame(keys)]
        indices = where["index"].to_list()
        assert where.past_sha256.to_list()==tensor_keys(panel.data["x"])
        directions = {a:v[indices].to(p) for a,v in vectors.items()}
        score_panel(output,diagnostics,panel,item,p,directions,fold)
        print(f"Fold {fold}: scored signed transport and matched controls over {len(indices)} windows",flush=True)
    values = with_columns(pd.DataFrame(output))
    anchor_parity(values,before,ANCHOR,ANCHOR)
    arms = before.arm.str.contains(r"_(?:full_response|probe)_")
    values = pd.concat((values,before[arms]),ignore_index=True)
    impact = pd.concat(diagnostics,ignore_index=True)
    np.testing.assert_allclose(impact.candidate_mse,impact.mse_reference-2*impact["dot"]+impact.direction_energy,
                               rtol=3e-8,atol=3e-11)
    later = later_only(values,pairs())
    later = later[later.checkpoint.eq(later.checkpoint.min())].assign(checkpoint=0)
    scores = pd.concat((fit_scores(values,pairs(),[0]),later),ignore_index=True)
    OUT.mkdir(exist_ok=True)
    values.to_csv(OUT/"physical_leads.csv.gz",index=False,compression=GZIP)
    impact.to_csv(OUT/"signed_by_lead.csv.gz",index=False,compression=GZIP)
    summarize(impact).to_csv(OUT/"signed_summary.csv",index=False)
    scores.to_csv(OUT/"paired.csv",index=False)
    file = phases(values)
    file.to_csv(OUT/"file_scores.csv",index=False)
    file.groupby(["scope","rate","arm"])[list(METRICS)].mean().to_csv(OUT/"absolute_scores.csv")
    options = {ANCHOR,"native","simple_refit",*(f"span_free_{a}_fixed" for a in ARMS)}
    PLOT_NAMES.update(span_free_signed_history_fixed="Signed history response",
                      span_free_motion_history_fixed="Energy-matched motion response",
                      span_free_shift_history_fixed="Misplaced history response")
    curves(values,OUT,0,options)
    save_receipt(OUT,"receipt.json",code=sha_file(Path(__file__)),issue=sha_file(ISSUED/"receipt.json"),
                 prior_directions=sha_file(RESPONSE/"receipt.json"),anchors=sha_file(EXPERTS/"receipt.json"),
                 data=bank.provenance,oracle_only=["window","lead"],new_native_denoises=0,new_confirmation_opened=0)
    print(scores.query("rate==0 and view=='full' and metric=='mse'")
          [["arm","reference","effect_pct","group_lo","group_hi"]].round(5).to_string(index=False),flush=True)


if __name__ == "__main__":
    configure()
    torch.backends.cuda.matmul.allow_tf32 = False
    run()
