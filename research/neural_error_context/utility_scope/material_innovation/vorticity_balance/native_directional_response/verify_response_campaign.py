"""Verify sealed work, equal-energy pairing, all physical leads, and scope."""

from pathlib import Path

import numpy as np
from PIL import Image

from acquire_poitiers import sha_file
from audit_local_opportunity import HIST_ISSUED, OUT as LOCAL, verify_stage
from fit_horizon_state import save_receipt,verify
from issue_direction_panel import KEYS,NAMES,OUT as ISSUED,ROOT,accepted
from score_components import checked
from score_direction_panel import ANCHOR,OUT as REVERSE

FORWARD = ROOT/"history_transport"/"scores"
OUT = ROOT/"verified_directions"


def checked_scores(root, roster, nplots):
    final = verify(root)
    csv = checked(root,"physical_leads.csv.gz")
    assert set(csv.checkpoint) == {0}
    assert set(csv.scope) == {"measured_original"}
    keys = ["fold", *KEYS, "arm"]
    assert not csv.duplicated(keys+["lead"]).any()
    assert csv.groupby(keys).lead.nunique().eq(20).all()
    found = csv[csv.arm.eq(ANCHOR)][keys[:-1]].drop_duplicates()
    assert len(found.merge(roster[keys[:-1]],on=keys[:-1],validate="one_to_one"))==len(roster)==len(found)
    paired = checked(root,"paired.csv")
    assert not paired.duplicated(["scope","rate","arm","reference","view","metric","checkpoint"]).any()
    assert final["new_native_denoises"] == final["new_confirmation_opened"] == 0
    figs = list(root.glob("*.png"))
    assert len(figs)==nplots and all(Image.open(fig).size==(1500,600) for fig in figs)
    if nplots:
        profiles = checked(root,"curves.csv")
        assert len(profiles)==40 and profiles.groupby("rate").lead.apply(list).tolist()==[list(range(1,21))]*2
    return final


def verify_gain(root):
    raw = checked(root,"signed_by_lead.csv.gz")
    keys = ["fold",*KEYS,"arm"]
    per = raw.groupby(keys).direction_energy.mean().unstack()
    np.testing.assert_allclose(per.to_numpy(),np.broadcast_to(per.iloc[:,0:1],per.shape),rtol=4e-6,atol=1e-13)
    np.testing.assert_allclose(raw.candidate_mse,raw.mse_reference-2*raw["dot"]+raw.direction_energy,
                               rtol=3e-8,atol=3e-11)


def run():
    tensors, roster, record = accepted()
    history, history_rows, forward = verify_stage()
    r, f = checked_scores(REVERSE,roster,4), checked_scores(FORWARD,roster,4)
    local = checked_scores(LOCAL,roster,0)
    assert r["issue"]==sha_file(ISSUED/"receipt.json") and f["issue"]==sha_file(HIST_ISSUED/"receipt.json")
    assert len(roster)==len(history_rows)==64 and roster.file.nunique()==16 and roster.group.nunique()==6
    assert set(roster.past_sha256)==set(history_rows.past_sha256)
    assert roster.content_unique.all() and not roster.terminal_shared_across_files.any()
    assert record["stages"]==forward["stages"]==[99,66,33,0]
    assert record["new_native_denoises"]==256 and record["reverse_passes"]==33
    assert record["derivative_linearity_verified"] and forward["offline_native_denoises"]==768
    assert max(roster.native_rms_m_s)<3e-8
    assert history_rows.filter(like="native_rms").to_numpy().max()<3e-8
    import torch
    torch.testing.assert_close(tensors["full_response"],tensors["within_block"]+tensors["cross_block"],
                               rtol=2e-5,atol=1e-8)
    assert len(tensors)==len(NAMES)+1 and len(history)==3
    assert local["truth_assisted"] and local["block"]==[5,16,16]
    assert len(checked(LOCAL,"block_coefficients.csv.gz"))==64*32*9
    verify_gain(REVERSE)
    verify_gain(FORWARD)
    OUT.mkdir(exist_ok=True)
    saves = {str(p.relative_to(ROOT)):sha_file(p/"receipt.json") for p in (ISSUED,HIST_ISSUED,REVERSE,FORWARD,LOCAL)}
    save_receipt(OUT,"receipt.json",code=sha_file(Path(__file__)),parents=saves,windows=64,originals=16,
                 sealed_independent_confirmation=True,lead_count=20,output_figures=8)
    print("Verified 64 sealed inputs, 16 originals, 20 leads, matched scale and eight real physical plots.")


if __name__=="__main__":
    run()
