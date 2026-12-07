"""Extend measured support ablations with a verified original training prefix."""

from inspect import getfile
from pathlib import Path

import pandas as pd

from acquire_poitiers import sha_file, write
from build_direct_oof import data_source, fold_data
from extend_mixed_budget import fit, ordered_draws, UPDATES
from fit_measured_scope import OUT as BASE, format_inputs, with_columns
from fit_piv_native import OUT as NATIVE_FITS
from fit_operator import predict
from fit_signed_state import inputs, readouts
from fit_strict_support import OUT as STRICT, strict_panels
from physical_scores import fit_scores
from run_innovations import read_json
from score_components import checked
from score_external import GZIP

ROOT = Path(__file__).resolve().parent
OUT = ROOT/"budget"
SEED = 42
ARMS = ("expanded_signed","expanded_motion","expanded_blank","strict_signed","strict_motion","strict_mispaired")


def run():
    normal, held, evidence = data_source()
    strict = strict_panels(normal)
    previous = tuple(root/str(SEED) for root in (BASE,NATIVE_FITS,STRICT))
    already = [read_json(root/"receipt.json") for root in previous]
    OUT.mkdir(exist_ok=True)
    manifest = OUT/"definition.json"
    data = dict(code=sha_file(__file__), protocol=sha_file(ROOT/"BUDGET_PROTOCOL.md"),
                evidence=evidence, trainer=sha_file(getfile(fit)),
                previous=[sha_file(root/"receipt.json") for root in previous], seeds=[SEED],
                arms=list(ARMS), steps=[480,UPDATES])
    if not manifest.exists():
        write(manifest,data)
    assert read_json(manifest)==data
    fresh, lineage, comparison = [], {}, []
    for fold,group in enumerate(held):
        with_native, panel, validation, ids, scope = fold_data(normal,group,fold)
        donor, _, held_strict, _, _ = fold_data(strict,group,fold)
        assert donor["rows"].equals(with_native["rows"]) and not held_strict["features"][-1][:,8:10].any()
        order = ordered_draws(donor["rows"], SEED+fold)
        labels = inputs(panel,ids)
        train_labels = inputs(donor, list(range(len(donor["rows"]))))
        for arm in ARMS:
            if arm.startswith("strict"):
                a,b = donor,held_strict
                family = 1 if arm.endswith("signed") else 2
            else:
                a,b = with_native,validation
                family = 0
            if arm.endswith(("motion","mispaired")):
                transform = arm.split("_")[-1]
                a,b = format_inputs(a,transform),format_inputs(b,transform)
            key = f"{fold}/{arm}"
            old = previous[family]/key
            assert sha_file(old/"receipt.json")==already[family]["fits"][key]
            assert read_json(old/"order.json")==order[:480]
            root = OUT/key
            mode_tag = arm if arm.endswith("blank") else f"{arm}_signed"
            net,mode,weight_delta,rms = fit(a,order,old,mode_tag,root,sha_file(manifest))
            scores = predict(net,b,list(range(len(ids))),mode)
            on_source = predict(net,a,list(range(len(a["rows"]))),mode)
            source_mse = ((on_source-train_labels.target).square()).mean().item()
            comparison.append(dict(scope=scope,arm=arm,fold=fold,parameter_difference=weight_delta,
                                   prefix_parity_rms_m_s=rms,source_mse960=source_mse))
            fresh.extend(dict(r,scope=scope) for r in readouts(labels,scores,arm,UPDATES,SEED,"measured",fold))
            lineage[key] = sha_file(root/"receipt.json")
            print(fold,arm,"verified 480 steps and extended to",UPDATES,flush=True)
    q = with_columns(pd.DataFrame(fresh))
    q.to_csv(OUT/"physical_leads.csv.gz",index=False,compression=GZIP)
    pd.DataFrame(comparison).to_csv(OUT/"prefix_parity.csv",index=False)
    full = checked(previous[0],"physical_leads.csv.gz")
    pure = checked(previous[2],"physical_leads.csv.gz")
    old = pd.concat((full,pure),ignore_index=True)
    old = old[old.checkpoint.eq(480)&old.arm.isin(ARMS)].assign(arm=lambda a:a.arm+"_480",checkpoint=0)
    refs = full[full.checkpoint.eq(0)&full.arm.isin(("measured_mean","measured_zero_mean","native","simple_refit"))]
    rows = pd.concat((q,old,refs),ignore_index=True)
    pairs = [(a,f"{a}_480") for a in ARMS]
    pairs.extend((("expanded_signed","expanded_motion"),("expanded_signed","expanded_blank"),
                  ("strict_signed","strict_motion"),("strict_signed","strict_mispaired"),
                  ("expanded_signed","strict_signed"),("expanded_motion","strict_motion")))
    pairs.extend((a,ref) for a in ARMS for ref in ("measured_mean","measured_zero_mean"))
    table = fit_scores(rows,pairs,(UPDATES,))
    table.to_csv(OUT/"paired.csv",index=False)
    files = ("physical_leads.csv.gz","prefix_parity.csv","paired.csv")
    write(OUT/"receipt.json",dict(definition=sha_file(manifest),fits=lineage,updates=len(lineage)*UPDATES,
          prefix_replay_updates=len(lineage)*480,new_native_denoises=0,new_confirmation_opened=0,
          products={p:sha_file(OUT/p) for p in files}))
    print(table.query("view=='full' & metric=='mse' & rate==0")
          [["scope","arm","reference","effect_pct","file_lo","file_hi"]].round(5).to_string(index=False))


if __name__ == "__main__":
    run()
