"""Compare resolved momentum direction across Native, history and the frozen blend."""

from fit_flux import BASE, DRIVEN, ROOT, evaluation_inputs

import pandas as pd
import torch
from torch.nn import functional as F

from acquire_poitiers import sha_file
from boundary_edges import Fold
from data_band import MatchedWindows
from episode_model import coarse
from fit_dictionary import BASIS, COVERAGE, EXPERTS, batches
from fit_horizon_state import save_receipt, verify
from fit_measured_scope import with_columns
from fit_pairs import AUX, auxiliary
from flux_context import moment
from frozen_blend import weights
from frozen_reference import FrozenReference, reference_receipts
from hidden_cache import HiddenArchive
from physical_fields import KEYS, SCOPES, geometry
from physical_scores import fit_scores
from probe_flux_direction import OUT as PREVIOUS, block, centered, divergence, orthogonal, score, unit
from regime_data import HISTORY
from ridge_data import FOLDS
from score_actual_transfer import anchor_parity
from score_components import checked
from score_external import GZIP
from train_prefix import configure

OUT = ROOT / "resolved_audit"
ARMS = ("native_resolved", "history_resolved", "blend_resolved", "reversed_resolved")


def directions(data, available, info):
    dx = data.anchor.new_tensor(info.dx_m.to_numpy()).double()[:, None, None, None] * 4
    dy = data.anchor.new_tensor(info.dy_m.to_numpy()).double()[:, None, None, None] * 4
    dt = data.anchor.new_tensor(info.actual_dt_s.to_numpy()).double()[:, None, None, None, None]
    b, h, p = (field.double() for field in (available["native"], available[HISTORY], data.anchor))
    vectors = []
    for velocity in (b, h):
        diff = F.pad(centered(coarse(velocity-p))[..., 1:-1, 1:-1], (1, 1, 1, 1))
        vectors.append(unit(orthogonal(block(diff), vectors), 1e-9))
    momentum_a, momentum_b, momentum_p = (divergence(moment(coarse(z)), dx, dy) for z in (b, h, p))
    candidates = (momentum_a, momentum_b, momentum_p, momentum_a.flip(2))
    return {name: unit(orthogonal(block(centered(v*dt)), vectors), 1e-10)
            for name, v in zip(ARMS, candidates)}


@torch.inference_mode()
def run():
    OUT.mkdir(exist_ok=True)
    geometry_rows, _, provenance = geometry()
    previous = checked(PREVIOUS, "physical_leads.csv.gz")
    old = checked(DRIVEN / "42_240", "physical_leads.csv.gz")
    coverage, basis, experts, aux = [verify(p) for p in (COVERAGE, BASIS, EXPERTS, AUX)]
    reference, identity = reference_receipts()
    bank, archive = MatchedWindows(), HiddenArchive()
    blend = weights()
    raw, coefficient = [], []
    for fold in range(len(FOLDS)):
        state = Fold(fold, bank.fold(fold))
        _, _, _, panels = batches(state, archive, fold, coverage, basis, experts)
        bound = FrozenReference(fold, reference)
        short = auxiliary(fold, aux)["forward"]
        for panel, packet, expert in panels:
            scope = panel.scope
            if scope not in SCOPES:
                continue
            p = expert if scope == SCOPES[0] else bound.replay(packet)[1]
            legal, _, roster = evaluation_inputs(panel, packet, fold, p, blend, archive, short)
            table = roster[KEYS].merge(geometry_rows[scope], on=KEYS, validate="one_to_one")
            assert table[KEYS].equals(roster[KEYS])
            score(panel, table, legal, directions(legal, panel.data["refs"], table), fold, raw, coefficient)
    frame = with_columns(pd.DataFrame(raw))
    anchor_parity(frame, old, BASE, BASE)
    kinds = ("signed", "positive", "demeaned")
    for kind in kinds:
        arm = f"{ARMS[0]}_{kind}"
        anchor_parity(frame, previous, arm, arm)
    choices = [(f"{arm}_{kind}", BASE) for arm in ARMS for kind in kinds]
    choices.extend((f"{ARMS[0]}_{kind}", f"{arm}_{kind}") for arm in ARMS[1:] for kind in kinds)
    paired = fit_scores(frame, choices, (1,))
    paired.to_csv(OUT / "paired.csv", index=False)
    frame.to_csv(OUT / "physical_leads.csv.gz", index=False, compression=GZIP)
    pd.concat(coefficient, ignore_index=True).to_csv(OUT / "coefficients.csv.gz", index=False, compression=GZIP)
    save_receipt(OUT, "receipt.json", code=sha_file(__file__), protocol=sha_file(ROOT/"RESOLVED_PROTOCOL.md"),
                 preceding=sha_file(PREVIOUS/"receipt.json"), geometry=provenance, baseline=identity,
                 data=bank.provenance, prior_native_direction_verified=True, offline=True,
                 new_native_denoises=0, new_confirmation_opened=0)
    print(paired.query('view=="full" and rate==0 and metric=="mse"')[
        ["scope", "arm", "reference", "effect_pct", "group_lo", "group_hi"]].round(5).to_string(index=False))


if __name__ == "__main__":
    configure()
    torch.backends.cuda.matmul.allow_tf32 = False
    run()
