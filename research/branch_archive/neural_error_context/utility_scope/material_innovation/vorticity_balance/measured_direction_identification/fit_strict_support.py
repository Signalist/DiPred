"""Complete observed-error matching under strictly zero Native history."""

from pathlib import Path

import pandas as pd
import torch

from acquire_poitiers import sha_file, write
from build_direct_oof import data_source, fold_data
import fit_operator
from fit_operator import predict, restore
from fit_measured_scope import OUT as PREV, SEEDS, STEPS, format_inputs, with_columns
from fit_piv_native import OUT as NATIVE_FITS
from fit_signed_state import inputs, readouts, schedule
from regime_data import HISTORY
from run_innovations import read_json
from score_components import checked
from score_external import GZIP

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "strict_support"
CONTROLS = {"strict_absolute": "absolute", "strict_mispaired": "mispaired", "strict_motion": "motion"}
PIV_ARMS = {"strict_signed": "solve_aligned", "strict_blank": "solve_blank"}
ISOLATED = ("strict_signed_forward_mask",)


def strict_panels(panels):
    return {name: dict(p, anchors=[a.flip(dims=(1,)) for a in p["anchors"]],
                       refs=dict(p["refs"], native=p["refs"][HISTORY])) for name, p in panels.items()}


def alignment(batch, predictions, seed, fold, scope, step, split):
    blank = predictions["strict_blank"]
    residual = batch.target - blank
    axis = (1, 3, 4)
    rows = []
    for arm, output in predictions.items():
        if arm == "strict_blank":
            continue
        delta = output - blank
        pair = (2 * residual * delta).mean(axis)
        energy = delta.square().mean(axis)
        mse = residual.square().mean(axis)
        improvement = mse - (batch.target - output).square().mean(axis)
        torch.testing.assert_close(improvement, pair-energy, atol=6e-9, rtol=1e-4)
        terms = torch.stack((mse, pair, energy, improvement), dim=-1).tolist()
        for r, series in zip(batch.rows, terms):
            for lead, (base, dot, squared, gain) in enumerate(series, 1):
                rows.append(dict(scope=scope, split=split, fold=fold, seed=seed, arm=arm, checkpoint=step,
                                 group=r["group"], file=r["file"], boundary=r["boundary"], rate=r["rate"],
                                 lead=lead, base_mse=base, twice_alignment=dot, increment_energy=squared,
                                 improvement=gain))
    return rows


def batch_rows(part):
    idx = list(range(len(part["rows"])))
    return inputs(part, idx)


def run():
    panels, groups, evidence = data_source()
    strict = strict_panels(panels)
    fit_operator.STEPS = STEPS
    for seed in SEEDS:
        out = OUT / str(seed)
        out.mkdir(parents=True, exist_ok=True)
        source, previous = PREV / str(seed), NATIVE_FITS / str(seed)
        historical = read_json(previous / "receipt.json")
        notes = dict(code=sha_file(__file__), trainer=sha_file(fit_operator.__file__),
                     design=sha_file(Path(fit_operator.__file__).with_name("local_context_operator.py")),
                     protocol=sha_file(ROOT/"STRICT_PROTOCOL.md"), archives=evidence,
                     source_roster=sha_file(source/"source_roster.csv"),
                     previous=sha_file(previous/"receipt.json"), seed=seed, steps=STEPS,
                     controls=CONTROLS)
        definition = out / "definition.json"
        if not definition.exists():
            write(definition, notes)
        assert read_json(definition) == dict(notes, steps=list(STEPS))
        roster = checked(source, "source_roster.csv")
        read_ids = ["file", "group", "boundary", "rate"]
        rows, attributions, fits = [], [], {}
        for fold, held in enumerate(groups):
            donor, test, observed, ids, scope = fold_data(strict, held, fold)
            assert not donor["features"][-1][:, 8:10].any()
            assert not observed["features"][-1][:, 8:10].any()
            assert donor["rows"][read_ids].equals(
                roster[roster.fold.eq(fold) & roster.pool.eq("wide")][read_ids].reset_index(drop=True))
            draws = schedule(donor, list(range(len(donor["rows"]))), seed + fold)
            prediction = {step: {} for step in STEPS}
            training = {}
            for arm, mode in {**PIV_ARMS, **CONTROLS}.items():
                match = f"{fold}/{arm}"
                if arm in PIV_ARMS:
                    folder = previous / match
                    assert sha_file(folder/"receipt.json") == historical["fits"][match]
                    assert read_json(folder/"order.json") == draws
                    learn, legal, method = donor, observed, mode
                else:
                    folder = out / match
                    learn, legal, method = format_inputs(donor, mode), format_inputs(observed, mode), "solve_aligned"
                    fit_operator.train_model(learn, method, seed, draws, folder, sha_file(definition), False)
                    fits[match] = sha_file(folder / "receipt.json")
                for step in STEPS:
                    head = restore(folder, step)
                    prediction[step][arm] = predict(head, legal, list(range(len(ids))), method)
                    if arm == "strict_signed":
                        prediction[step][ISOLATED[0]] = predict(head, legal, list(range(len(ids))), "solve_blank")
                    if step == STEPS[-1]:
                        training[arm] = predict(head, learn, list(range(len(donor["rows"]))), method)
                        if arm == "strict_signed":
                            training[ISOLATED[0]] = predict(head, learn, list(range(len(donor["rows"]))), "solve_blank")
                print(seed, fold, arm, "verified strict support", flush=True)
            labels = inputs(test, ids)
            for step, values in prediction.items():
                for arm, forecast in values.items():
                    rows.extend(dict(r, scope=scope) for r in readouts(labels, forecast, arm, step, seed, "measured", fold))
                attributions.extend(alignment(labels, values, seed, fold, scope, step, "outer"))
            attributions.extend(alignment(batch_rows(donor), training, seed, fold, scope, STEPS[-1], "fit"))
        table = with_columns(pd.DataFrame(rows))
        keys = ["scope","file","group","boundary","rate","arm","checkpoint"]
        assert not table.duplicated(keys+["lead"]).any() and table.groupby(keys).lead.nunique().eq(20).all()
        files = {"physical_leads.csv.gz": table, "alignment.csv.gz":pd.DataFrame(attributions)}
        for name, values in files.items():
            values.to_csv(out/name, index=False, compression=GZIP)
        write(out/"receipt.json", dict(definition=sha_file(definition), fits=fits, updates=len(fits)*STEPS[-1],
              new_native_denoises=0, new_confirmation_opened=0, products={k:sha_file(out/k) for k in files}))


if __name__ == "__main__":
    run()
