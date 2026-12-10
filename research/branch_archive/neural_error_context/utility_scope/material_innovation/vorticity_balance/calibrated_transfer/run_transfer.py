"""Run frozen comparisons without opening targets until all forecasts are committed."""

import argparse
import json
import os
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch

from acquire import fingerprint, save, take_source
from cf_archive import canonical
from cylinder_data import BASE, HISTORY
from episode_data import Support
from fit_confidence import clock_apply
from fit_cylinder_state import OUT, SNAPSHOTS, predict, restore, verify_clock
from fit_material import set_device
from history_basis import native_defaults
from issue_cylinder_state import TIMES, frozen_spatial_issue
from kinematics_data import digest
from motion_controls import RESULTS as MOTION, SEEDS, transformed
from motion_query import CANDIDATES, RESULTS as QUERY, legal_bank
from projected_phase import short_issues
from revision_data import REFS
from revision_refs import compare_simple
from state_data import CHECKPOINT
from transfer_inventory import CALIBRATION, HERE, RESULT, VORTICITY, read, write

CACHE = Path(os.environ.get("DIPRED_CALIBRATED_TRANSFER_CACHE", "/tmp/dipred-calibrated-transfer-v1"))
CALIBRATED = "motion_fit_clock"


def read_json(path):
    return json.loads(path.read_text())


def cache_paths():
    prefix = digest(RESULT)[:20]
    return tuple(CACHE / f"{prefix}-{stage}.pt" for stage in ("issued", "target"))


class CaptureReference:
    def __init__(self, reference):
        self.reference = reference
        self.native = reference.native
        self.fields = None

    @property
    def denoises(self):
        return self.reference.denoises

    def __call__(self, x):
        self.fields = self.reference(x)
        return self.fields


class FrozenPanels:
    def __init__(self):
        transfer = read_json(CALIBRATION)
        assert digest(QUERY / "receipt.json") == transfer["references"]["history_motion"]
        assert digest(VORTICITY / "forecast/smoothing_scope/receipt.json") == transfer["references"]["spatial"]
        assert digest(VORTICITY / "forecast/data_receipt.json") == transfer["references"]["native_and_baselines"]
        motion = read_json(MOTION / "receipt.json")
        queries = read_json(QUERY / "receipt.json")["models"]
        self.mid = frozen_spatial_issue("midpoint")
        self.mid.engine.reference = CaptureReference(self.mid.engine.reference)
        self.history = frozen_spatial_issue("history_endpoint")
        self.helper = Support()
        self.seed = {}
        self.weights = {}
        for seed in SEEDS:
            s = str(seed)
            spec = transfer["candidates"][s]
            state = canonical("support", seed)[0]
            path = OUT / s / "motion_support_600.pt"
            assert digest(path) == spec["motion_weight"]
            parallel_spec = motion["parameters"]["motion_parallel"][s]
            controls = {}
            for mode, arm in CANDIDATES.items():
                spec_control = queries[mode][s]
                controls[mode] = restore(arm, SNAPSHOTS[-1], QUERY / mode / s, {"heads": {arm: spec_control}})
                self.weights[f"{mode}__{s}"] = spec_control["weights"]["600"]
            parallel = restore("parallel", SNAPSHOTS[-1], MOTION / "motion_parallel" / s,
                               {"heads": {"parallel": parallel_spec}})
            self.weights[f"motion_parallel__{s}"] = parallel_spec["weights"]["600"]
            self.weights[f"motion_support__{s}"] = spec["motion_weight"]
            self.seed[seed] = (state, {int(r): v for r, v in spec["fit_clock"].items()}, controls, parallel)

    def __call__(self, x, table):
        # This endpoint is computed independently before issuing the DiPred path.
        native_defaults()
        h = self.history.engine.run(x)
        assert self.history.engine.steps == []
        hist = self.history.predict(x, h, table)
        known = self.mid.engine.forecast(x)
        assert self.mid.engine.steps == TIMES
        rms = (h-known["history_endpoint"]).square().mean().sqrt().item()
        assert rms < .001, rms
        refs = dict(x=x, **self.mid.engine.reference.fields)
        compare_simple(refs)
        center = self.mid.predict(x, known["midpoint"], table, known["native"])
        with torch.inference_mode():
            short = short_issues(x, self.helper)
            bank = dict(x=x, native=known["native"], history_endpoint=known["history_endpoint"],
                        hindcast=short, **{BASE: center})
            pure = dict(x=x, history_endpoint=h, hindcast=short, **{HISTORY: hist})
            prepared = {
                "motion_history_query": legal_bank(bank, table, "motion_history_query"),
                "motion_zero_native": legal_bank(pure, table, "motion_zero_native"),
            }
            assert set(prepared["motion_zero_native"]) == {"x", "history_endpoint", "hindcast", HISTORY}
            parallel_bank = transformed(bank, table, "motion_parallel", {})
            result = {k: refs[k] for k in (*REFS, "simple_release")}
            result.update({BASE:center, HISTORY:hist})
            for seed, (state, clock, controls, parallel) in self.seed.items():
                raw = predict(state, bank, table, "motion_support")
                result[f"motion_support__{seed}"] = raw
                result[f"{CALIBRATED}__{seed}"] = clock_apply(clock, table, center, raw-center)[0]
                result[f"motion_parallel__{seed}"] = predict(parallel, parallel_bank, table, "parallel")
                for mode, arm in CANDIDATES.items():
                    result[f"{mode}__{seed}"] = predict(controls[mode], prepared[mode], table, arm)
            assert all(v.shape == x.shape and v.isfinite().all() for v in result.values())
            return {k:v.cpu() for k,v in result.items()}, rms


def validate_issue(path):
    receipt = read_json(HERE/"issue.json")
    assert receipt["issued_sha256"] == digest(path)
    assert receipt["freeze_sha256"] == digest(RESULT)
    assert receipt["observation_ledger_sha256"] == digest(HERE/"issued.csv")
    return receipt


def issue(config):
    acquired, target = cache_paths()
    if acquired.exists() and (HERE/"issue.json").exists():
        validate_issue(acquired)
        return
    assert not target.exists(), "target tensor already exists ahead of a verified issuance"
    set_device()
    forecaster = FrozenPanels()
    observations, forecasts, ledger, timing = [], [], [], []
    for record in config["source_data"]:
        observed, metadata = take_source(record, "observed")
        table = pd.DataFrame(metadata).assign(dx=config["projected_dx"], dy=config["projected_dy"])
        x = observed.cuda()
        torch.cuda.synchronize()
        start = perf_counter()
        fields, rms = forecaster(x, table)
        torch.cuda.synchronize()
        timing.append(dict(file=record["file"], windows=len(table), panel_batch_ms=1000*(perf_counter()-start),
                           observed_history_path_rms=rms))
        observations.append(observed)
        forecasts.append(fields)
        ledger.extend(dict(d, known_reynolds_use=record["earlier_group"], setting=record["setting"],
                           frequency=record["frequency"], x_sha256=fingerprint(z), native_sha256=fingerprint(b),
                           native_denoises=4, zero_native_denoises=0, steps=TIMES)
                      for d, z, b in zip(metadata, observed, fields["native"]))
        print(record["file"], len(table), "observed-only windows issued", flush=True)
    pred = {k: torch.cat([f[k] for f in forecasts]) for k in forecasts[0]}
    save(dict(x=torch.cat(observations), rows=ledger, prediction=pred), acquired)
    pd.DataFrame(ledger).to_csv(HERE/"issued.csv", index=False)
    pd.DataFrame(timing).to_csv(HERE/"issuance_timing.csv", index=False)
    write(HERE/"issue.json", dict(freeze_sha256=digest(RESULT), issued_path=acquired.name,
          issued_sha256=digest(acquired), observation_ledger_sha256=digest(HERE/"issued.csv"),
          issue_code_sha256=digest(Path(__file__)), time_table_sha256=digest(HERE/"issuance_timing.csv"),
          frozen_weight_sha256=forecaster.weights, native_checkpoint_sha256=digest(CHECKPOINT),
          native_window_labels=TIMES, native_denoises=sum(d["native_denoises"] for d in ledger),
          zero_native_denoises=0, training_updates=0, windows=len(ledger), files=len(observations),
          observed_only=True, independent_confirmation_files_opened=0))


def targets(config):
    acquired, path = cache_paths()
    recorded = validate_issue(acquired)
    if path.exists() and (HERE/"target.json").exists():
        assert read_json(HERE/"target.json")["target_sha256"] == digest(path)
        return
    fields, ledger = [], []
    for record in config["source_data"]:
        y, metadata = take_source(record, "target")
        fields.append(y)
        ledger.extend(dict(m, target_sha256=fingerprint(v)) for m,v in zip(metadata,y))
    # This byte-verified local archive includes floating-point clock metadata.
    observed = torch.load(acquired, map_location="cpu", weights_only=False)
    known = pd.DataFrame(observed["rows"])
    got = pd.DataFrame(ledger)
    for key in ("file", "member", "rate", "boundary", "origin", "time_observed",
                "time_first_target", "time_last_target"):
        assert known[key].equals(got[key]), key
    y = torch.cat(fields)
    verify_clock(known, {"x":observed["x"], "y":y})
    got.to_csv(HERE/"target_ledger.csv", index=False)
    save(dict(y=y, rows=ledger), path)
    write(HERE/"target.json", dict(issued_sha256=recorded["issued_sha256"], target_path=path.name,
          target_sha256=digest(path), target_code_sha256=digest(Path(__file__)),
          ledger_sha256=digest(HERE/"target_ledger.csv"),
          exact_clock_pairs=len(got)//2, common_physical_leads_count=len(got)*5,
          target_windows=len(got), independent_confirmation_files_opened=0))
    print(len(got), "target windows projected after verified issuance", flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=("issue", "targets"))
    stage = cli.parse_args().stage
    (issue if stage=="issue" else targets)(read())
