"""Separate learned use of observed responses from issued-query responses."""

from fit_response import ARMS, ROOT, STEPS, prepare_test

from dataclasses import replace

import numpy as np
import pandas as pd
import torch

from acquire_poitiers import sha_file
from boundary_edges import Fold
from data_band import MatchedWindows
from driven_state import predict
from fit_dictionary import BASIS, COVERAGE, EXPERTS, batches
from fit_edges import OUT as EDGE
from fit_horizon_state import save_receipt, verify
from fit_pairs import AUX, auxiliary
from frozen_blend import weights
from frozen_reference import FrozenReference, reference_receipts
from hidden_cache import HiddenArchive
from physical_fields import KEYS
from response_head import ResponseHead
from ridge_data import FOLDS
from score_components import checked
from score_external import GZIP
from train_prefix import configure

OUT = ROOT/"path_audit"
PRIMARY = ARMS[0]


def variants(data, mode):
    observed = replace(data,value={**data.value,PRIMARY:data.value[mode]})
    query = replace(data,query={**data.query,PRIMARY:data.query[mode]})
    both = replace(observed,query=query.query)
    return (("observed",observed),("query",query),("both",both))


def effects(panel,data,model,fold,expected):
    primary = predict(model,data,PRIMARY)[0].double()
    target = panel.data["y"].double()
    anchor = data.anchor.double()
    receipt = panel.data["rows"][KEYS[:-1]].reset_index(drop=True)
    powers = (primary-target).square().mean((1,3,4)).cpu().numpy()
    known = receipt.assign(slot=np.arange(len(primary))).merge(
        expected[KEYS[:-1]+["lead","mse"]],on=KEYS[:-1],validate="one_to_many")
    known = known.sort_values(["slot","lead"])
    assert len(known)==len(primary)*20
    np.testing.assert_allclose(powers.ravel(),known.mse,rtol=3e-5,atol=1e-8)
    axes = (1,2,3,4)
    base_power = (target-anchor).square().mean(axes)
    incumbent = (target-primary).square().mean(axes)
    correction_power = (primary-anchor).square().mean(axes)
    output = []
    for mode in ARMS[1:]:
        variants_ = variants(data,mode)
        if mode=="reordered_support":
            assert torch.equal(data.query[mode],data.query[PRIMARY])
            variants_ = variants_[:1]
        for path,package in variants_:
            field = predict(model,package,PRIMARY)[0].double()
            changed = (primary-field).square().mean(axes)
            loss = (target-field).square().mean(axes)
            signed = 2*((target-primary)*(field-primary)).mean(axes)
            torch.testing.assert_close(incumbent-loss,signed-changed,atol=5e-17,rtol=1e-9)
            output.append(receipt.assign(scope=panel.scope,fold=fold,variant=mode,path=path,
                mse_change_vs_blend_pct=(100*(loss-incumbent)/base_power).cpu().numpy(),
                change_over_correction_power=(changed/correction_power.clamp_min(1e-20)).cpu().numpy(),
                change_power=changed.cpu().numpy(),correction_power=correction_power.cpu().numpy()))
    return output


@torch.inference_mode()
def run():
    OUT.mkdir(exist_ok=True)
    fit = ROOT/"future_fit"
    registered = checked(fit,"physical_leads.csv.gz").query('arm=="phase_response" and checkpoint==240')
    dataset,archive = MatchedWindows(),HiddenArchive()
    refs,_ = reference_receipts()
    combo = weights()
    specs = [verify(p) for p in (COVERAGE,BASIS,EXPERTS,AUX)]
    roster = checked(EDGE/"42","roster.csv.gz").query('split=="source"')
    records_ = []
    for fold in range(len(FOLDS)):
        bank = Fold(fold,dataset.fold(fold))
        _,_,_,held = batches(bank,archive,fold,*specs[:3])
        reference = FrozenReference(fold,refs)
        short = auxiliary(fold,specs[3])["forward"]
        folder = fit/str(fold)/PRIMARY
        path = folder/f"step{STEPS[-1]}.pt"
        assert sha_file(path)==verify(folder)["products"][path.name]
        model = ResponseHead().cuda().eval()
        model.load_state_dict(torch.load(path,map_location="cpu",weights_only=True))
        cases = prepare_test(held,reference,short,fold,archive,combo,roster[roster.fold.eq(fold)],[],[])
        for panel,data in cases:
            known = registered[registered.scope.eq(panel.scope)&registered.fold.eq(fold)]
            records_.extend(effects(panel,data,model,fold,known))
    frame = pd.concat(records_,ignore_index=True)
    frame.to_csv(OUT/"by_window.csv.gz",index=False,compression=GZIP)
    keys = ["scope","rate","variant","path"]
    metrics = ("mse_change_vs_blend_pct","change_over_correction_power","change_power","correction_power")
    rows = frame.groupby([*keys,"file"])[list(metrics)].mean().groupby(level=keys).mean().reset_index()
    rows.to_csv(OUT/"summary.csv",index=False)
    save_receipt(OUT,"receipt.json",code=sha_file(__file__),fit=sha_file(fit/"receipt.json"),
                 same_weights=True,point_replay=True,new_native_denoises=0,new_confirmation_opened=0)
    print(rows.round(6).to_string(index=False))


if __name__=="__main__":
    configure()
    torch.backends.cuda.matmul.allow_tf32 = False
    run()
