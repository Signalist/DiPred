"""Score the released SimpleRes and historical standalones on every development panel."""

import inspect
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from acquire_poitiers import sha_file, write
from fit_signed_state import inputs, readouts
from fit_state import path as model_path, restored
from issued import Library, prior_fields
from probe_repeatability import PANEL_NAMES, load_panels
from ridge_data import FOLDS, fold_arrays
from score_external import GZIP
from state_data import OUT as ORIGINAL, UNIT
from train_prefix import configure

ROOT = Path(__file__).resolve().parent
NAMES = ("simple_refit", "fforma6", "empirical")


@torch.inference_mode()
def run():
    configure()
    panels, _, evidence = load_panels()
    content = ORIGINAL / "cache.json"
    normalization = json.loads(content.read_text())["normalization"]
    simple = restored("simple_fit", 42)
    history = Library(True)
    rows, parity = [], []
    for scope, panel in zip(PANEL_NAMES, panels):
        x = panel["x"]
        b = panel["b"]
        mean = x.new_tensor(normalization["mean"]).view(1, 2, 1, 1, 1)
        scale = x.new_tensor(normalization["std"]).view(1, 2, 1, 1, 1)
        simple_values, fforma, empirical = [], [], []
        for a, native in zip(x.split(8), b.split(8)):
            simple_values.append(native + UNIT * simple.encoder((a - mean) / scale, (native - mean) / scale))
            fforma.append(history.ff(a))
            empirical.append(prior_fields(history.bank.spec.hist, a)[1])
        values = dict(zip(NAMES, map(torch.cat, (simple_values, fforma, empirical))))
        for name, value in values.items():
            assert value.shape == x.shape and value.isfinite().all()
            if name in panel["refs"]:
                rms = (value - panel["refs"][name].to(value)).square().mean((1, 2, 3, 4)).sqrt()
                assert rms.max().item() < 1e-5, (scope, name, rms.max().item())
                parity.append(dict(scope=scope, arm=name, max_rms_m_s=rms.max().item(), windows=len(x)))
        for fold, held in enumerate(FOLDS):
            _, ids = fold_arrays(panel["rows"].to_dict("records"), held)
            batch = inputs(panel, ids)
            for name, value in values.items():
                rows.extend(dict(row, scope=scope) for row in readouts(batch, value[ids], name, 0, 42, "numerical", fold))
    result = pd.DataFrame(rows)
    result = result.assign(first=result.mse.where(result.lead.eq(1)), early5=result.mse.where(result.lead.le(5)),
                           late5=result.mse.where(result.lead.ge(16)))
    identity = ["scope", "file", "rate", "boundary", "arm"]
    assert not result.duplicated(identity + ["lead"]).any() and result.groupby(identity).lead.nunique().eq(20).all()
    assert np.isfinite(result.mse).all()
    score = ROOT / "comparator_leads.csv.gz"
    checks = ROOT / "comparator_parity.csv"
    result.to_csv(score, index=False, compression=GZIP)
    pd.DataFrame(parity).to_csv(checks, index=False)
    print(pd.DataFrame(parity).to_string(index=False), flush=True)
    write(ROOT / "comparator_receipt.json", dict(code=sha_file(__file__), data=evidence,
          simple_weights=sha_file(model_path("simple_fit", 42)), normalization=sha_file(content),
          historical_library=sha_file(inspect.getfile(Library)), historical_prior=sha_file(inspect.getfile(prior_fields)),
          new_native_denoises=0, new_confirmation_opened=0, new_training_updates=0,
          products={f.name: sha_file(f) for f in (score, checks)}))


if __name__ == "__main__":
    run()
