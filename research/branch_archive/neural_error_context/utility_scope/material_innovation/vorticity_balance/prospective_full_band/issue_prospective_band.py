"""Issue the locked 20-to-20 panel using one shared Native trajectory per window."""

import argparse
import os
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch

from acquire import fingerprint, save, take_source
from blend_lead_opportunity import blend
from boundary_control import model as restore_direct
from build_issue import aux_full, load, short_forecasts
from cf_archive import STATES, canonical
from cylinder_data import BASE
from episode_data import Support
from fit_confidence import OUT as CONFIDENCE, clock_apply
from fit_cylinder_state import predict
from history_basis import native_defaults
from issue_capacity_support import StrictHistory
from issue_cylinder_state import TIMES, frozen_spatial_issue
from issue_innovations import checkpoint, estimate
from kinematics_data import digest
from motion_controls import SEEDS
from objective_joint_lead import restore as restore_boundary
from projected_phase import short_issues
from register_prospective_band import HERE, LOCK, observed, register
from revision_refs import compare_simple
from run_innovations import read_json, write
from state_data import CHECKPOINT
from strict_motion_band import FrozenHistory, restore as restore_strict
from train_lead_transition import Issued, restore as restore_lead
from train_prefix import configure
from train_spatial_band_motion import edge_features, restore as restore_band
from transfer_band_motion import recompose

CACHE = Path(os.environ.get("DIPRED_PROSPECTIVE_FULL_BAND_CACHE", "/tmp/dipred-prospective-full-band-v1"))
AUDIT = HERE / "online.csv"
ISSUE = HERE / "issue.json"
LOCKED_CANDIDATE = HERE.parent / "residual_motion_objective"
SHARED = ("native", "simple_refit", "simple_release", "linear", "strong_direct", "strong_state_history",
          "prior_final", "ordinary_logit", "ordinary_ridge", "fforma6", "empirical", "persistence", "past_mean")


def paths():
    prefix = digest(LOCK)[:20]
    return tuple(CACHE / f"{prefix}-{stage}.pt" for stage in ("issued", "target"))


class CapturedReference:
    """Expose comparator outputs from the forecast that the spatial model already requests."""

    def __init__(self, original):
        self.original = original
        self.native = original.native
        self.fields = None

    @property
    def denoises(self):
        return self.original.denoises

    def __call__(self, x):
        self.fields = self.original(x)
        return self.fields


class FrozenSeed:
    def __init__(self, seed, clock, mixture, detail):
        self.motion = canonical("support", seed)[0]
        self.clock = {int(k): v for k, v in clock.items()}
        self.anchor = checkpoint(seed, "history", full_fit=True)
        self.pure_history = StrictHistory(seed)
        self.context = Issued(seed)
        self.bands = restore_band(seed, ("full", "low_only", "full_proxy", "full_shift"))
        self.free = restore_boundary(seed, ("free",))["free"]
        self.direct = restore_direct(seed, "direct_proxy")
        self.edge = restore_lead(seed, ("edge_proxy",))["edge_proxy"]
        self.strict_context = FrozenHistory(seed)
        self.strict = restore_strict(seed)
        self.mixture = mixture
        self.detail = {int(k): (torch.tensor(v["shrink"]), torch.tensor(v["line"])) for k, v in detail.items()}

    def native_anchor(self, x, bank, index, native, endpoint, spatial, rate):
        center = bank[BASE]
        raw = predict(self.motion, bank, index, STATES["support"])
        aligned = clock_apply(self.clock, index, center, raw-center)[0]
        return estimate(self.anchor, x, aligned, native, endpoint, spatial, rate, "history")

    @torch.inference_mode()
    def readout(self, x, a, h, b, aux, past, index, rate):
        rates = x.new_full((len(x),), rate)
        shared = self.context.readout(x, a, h, b, aux, rates, past)
        q, tokens, base, direction = (shared[k] for k in ("proxy", "tokens", "base", "history"))
        common, native_high, history_high = edge_features(base, b, h, x)
        features = {
            "full": native_high,
            "low_only": native_high,
            "full_proxy": history_high,
            "full_shift": native_high.roll(11, dims=-1),
        }
        result = {arm: model(torch.cat((q, common, features[arm]), 1), tokens, base, direction, arm)[0].cpu()
                  for arm, model in self.bands.items()}
        direct = self.direct(q, tokens, base, direction, "direct_proxy")[0]
        edge = self.edge(q, tokens, base, direction, "edge_proxy")[0]
        result.update(wide=base.cpu(), strong_native=a.cpu(), strict_history=h.cpu(),
                      free_boundary=self.free(q, tokens, base, direction, "free")[0].cpu(),
                      fit_blend=blend(self.mixture, index, direct, edge).cpu(),
                      strict_full=self.strict(*self.strict_context.fields(x, h, aux, rates, past), "full")[0].cpu())
        result.update(recompose(result["low_only"], result["wide"], result["strict_history"], self.detail, index))
        return result


class Forecaster:
    def __init__(self):
        self.spatial = frozen_spatial_issue("midpoint")
        self.spatial.engine.reference = CapturedReference(self.spatial.engine.reference)
        self.history_spatial = frozen_spatial_issue("history_endpoint")
        self.helper = Support()
        clock = read_json(CONFIDENCE / "receipt.json")["models"]
        opportunity = read_json(HERE.parent / "joint_lead_readout/opportunity/receipt.json")
        details = read_json(LOCKED_CANDIDATE / "forcing_extension/issued.json")["source_details"]
        self.seed = {s: FrozenSeed(s, clock[str(s)]["clock"]["fit_clock"],
                                  opportunity["source_fit_coefficients"][str(s)], details[str(s)]) for s in SEEDS}

    @torch.no_grad()
    def __call__(self, x, rate):
        assert x.ndim == 5 and x.shape[1:] == (2, 20, 32, 64) and x.isfinite().all() and rate in (1, 2)
        x = x.contiguous()
        index = pd.DataFrame(dict(rate=[rate]*len(x), dx=self.spatial.dx, dy=self.spatial.dy, dt=.02*rate))
        native_defaults()
        with torch.enable_grad():
            hist = {s: f.pure_history(x, rate) for s, f in self.seed.items()}
        assert all(f.pure_history.spatial.engine.steps == [] for f in self.seed.values())

        known = self.spatial.engine.forecast(x)
        refs = self.spatial.engine.reference
        assert self.spatial.engine.steps == TIMES and refs.denoises == 4*len(x)
        b, endpoint = known["native"], known["history_endpoint"]
        with torch.enable_grad():
            center = self.spatial.predict(x, known["midpoint"], index, b)
            history_spatial = self.history_spatial.predict(x, endpoint, index)
        bank = dict(x=x, native=b, history_endpoint=endpoint, hindcast=short_issues(x, self.helper), **{BASE: center})
        pool = dict(x=x, **refs.fields)
        compare_simple(pool)
        past = short_forecasts(x, self.helper).cuda()
        aux = aux_full(x, self.helper).cuda()
        forecasts = {}
        for s, f in self.seed.items():
            a = f.native_anchor(x, bank, index, b, endpoint, history_spatial, rate)
            forecasts[str(s)] = f.readout(x, a, hist[s], b, aux, past, index, rate)
        shared = {k: pool[k].cpu() for k in SHARED}
        assert all(p.shape == x.shape and torch.isfinite(p).all()
                   for p in [*shared.values(), *(v for group in forecasts.values() for v in group.values())])
        return shared, forecasts


def check_parity(engine):
    archive, index = load("registered_replay", past_only=True)
    metrics = []
    for rate, part in index.groupby("rate"):
        chosen = part.index[~part.file.duplicated()].to_numpy()[:2]
        x = archive["x"][chosen].cuda().contiguous()
        native, seeds = engine(x, int(rate))
        aux = archive["auxiliary"][chosen].cuda()
        past = archive["past_issues"][chosen].cuda()
        clock = part.loc[chosen, ["rate"]]
        native_cached = archive["references"]["native"][chosen]
        for seed in SEEDS:
            f = engine.seed[seed]
            a, h = (archive["anchors"][seed][k][chosen] for k in ("A", "H"))
            cached = f.readout(x, a.cuda(), h.cuda(), native_cached.cuda(), aux, past, clock, int(rate))
            cached["native"] = native_cached
            for arm, expected in cached.items():
                actual = native[arm] if arm == "native" else seeds[str(seed)][arm]
                delta = actual - expected
                for pos, row in enumerate(chosen):
                    peak = delta[pos].abs().max().item()
                    rms = delta[pos].square().mean().sqrt().item()
                    print("parity", rate, seed, arm, index.file[row], f"{rms:.6g}", f"{peak:.6g}", flush=True)
                    assert rms < .001 and peak < .006, (rate, seed, arm, peak, rms)
                    metrics.append(dict(seed=seed, arm=arm, rate=int(rate), file=index.file[row],
                                        boundary=index.boundary[row], rms=rms, max_abs=peak))
    pd.DataFrame(metrics).to_csv(AUDIT, index=False)
    print("verified", len(metrics), "old-window comparisons", flush=True)


def validate_issue(path):
    receipt = read_json(ISSUE)
    for key, file in {"freeze": LOCK, "observed_audit": HERE / "observed_content.json", "online": AUDIT,
                      "code": Path(__file__), "tensor": path, "issued_csv": HERE / "issued.csv"}.items():
        assert receipt[key] == digest(file), key
    assert receipt["native_checkpoint"] == digest(CHECKPOINT)
    assert receipt["native_steps"] == TIMES and receipt["native_denoises"] == 4*receipt["windows"]
    assert receipt["strict_denoises"] == 0 and not receipt["target_velocity_read"]
    return receipt


def issue():
    registration = register()
    content = observed(registration)
    output, targets = paths()
    if ISSUE.exists():
        validate_issue(output)
        return
    assert not targets.exists(), "targets found without validated issuance"
    engine = Forecaster()
    check_parity(engine)
    ledger, input_cache, native_cache, seed_cache = [], [], [], []
    for record in registration["source_data"]:
        x, meta = take_source(record, "observed")
        assert [fingerprint(a) for a in x] == content["observations"][record["file"]]["windows"]
        native, seed = {}, {}
        for rate in (1, 2):
            pos = np.array([i for i, m in enumerate(meta) if m["rate"] == rate])
            started = perf_counter()
            common, forecasts = engine(x[pos].cuda(), rate)
            torch.cuda.synchronize()
            ms = (perf_counter()-started)*1000
            for i, row in enumerate(pos):
                meta[row].update(x_sha256=fingerprint(x[row]), native_sha256=fingerprint(common["native"][i]),
                                 native_denoises=4, strict_denoises=0, batch_size=len(pos), batch_ms=ms,
                                 native_steps=",".join(map(str, TIMES)))
            native[rate], seed[rate] = common, forecasts
        order = torch.tensor([0, 2, 1, 3])
        native_cache.append({k: torch.cat((native[1][k], native[2][k]))[order] for k in SHARED})
        seed_cache.append({s: {k: torch.cat((seed[1][s][k], seed[2][s][k]))[order] for k in seed[1][s]}
                           for s in seed[1]})
        input_cache.append(x)
        ledger.extend(meta)
        print(record["file"], "four windows issued", flush=True)
    issued = HERE / "issued.csv"
    pd.DataFrame(ledger).to_csv(issued, index=False)
    shared = {k: torch.cat([n[k] for n in native_cache]) for k in SHARED}
    predictions = {s: {k: torch.cat([n[s][k] for n in seed_cache]) for k in seed_cache[0][s]}
                   for s in seed_cache[0]}
    assert [fingerprint(v) for v in shared["native"]] == [m["native_sha256"] for m in ledger]
    save(dict(x=torch.cat(input_cache), rows=ledger, shared=shared, predictions=predictions), output)
    write(ISSUE, dict(freeze=digest(LOCK), observed_audit=digest(HERE / "observed_content.json"), online=digest(AUDIT),
                     candidate=digest(LOCKED_CANDIDATE / "prospective_candidate.json"),
                     code=digest(Path(__file__)), tensor=digest(output), file=output.name, issued_csv=digest(issued),
                     native_checkpoint=digest(CHECKPOINT), native_steps=TIMES, files=registration["source_files"],
                     windows=len(ledger), seeds=list(SEEDS), native_denoises=4*len(ledger), strict_denoises=0,
                     target_velocity_read=False, independent_confirmation_opened=0))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit", action="store_true", help="check only previously issued windows")
    args = parser.parse_args()
    configure()
    if args.audit:
        check_parity(Forecaster())
    else:
        issue()
