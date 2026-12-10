"""Refit the staged continuation on observed-only chronological query variants."""

from dataclasses import replace
from pathlib import Path

import pandas as pd
import torch

from assembled_packets import load_common
from audit_coverage import write
from build_relative_source import OUT as SOURCE
from causal_transport import fit
from context_data import SIGNED
from fit_dynamic import setup
from fit_phase import GZIP, save, trusted
from kinematics_data import digest

from fit_coverage import BASE, DIRECT, OUT as INITIAL, SEED, evaluate
from repeat_coverage import CONTROL, OUT as FITTED
from repeat_inputs import OUT as INPUT_REP, saved_schedule
from score_coverage import METRICS, action_terms
from score_replication import GROUPS, SEEDS, file_metrics, final_mean, load, stages

HERE = Path(__file__).resolve().parent
OUT = HERE / "observed_query"
NATURAL = "observed_chronological_query"
MATCH = "observed_directions_native_energy"
ARMS = (NATURAL, MATCH)
ACTUAL = "new_domain"
REFLECTED = "new_reflected_phase"
MOTION = "new_motion_context"


@torch.no_grad()
def substitute(p, arm, describe=False):
    field = p.features
    q = field.phase
    # Shared channels 2:4 are the strict history forecast relative to the final observation.
    history = q.shared[:, 2:4].double().sinh()
    history_level = history.mean(2, keepdim=True)
    history_phase = history-history_level
    native_phase = q.phase[SIGNED].double().sinh()
    native_norm = native_phase.norm(dim=1, keepdim=True)
    history_norm = history_phase.norm(dim=1, keepdim=True)
    has_direction = history_norm > 1e-10
    shared = q.shared
    if arm == NATURAL:
        query = history_phase
        aggregate = (history_phase.square().mean((1, 2), keepdim=True)+1e-40).sqrt()
        shared = q.shared.clone()
        shared[:, 6:8] = history_level.asinh().to(shared.dtype)
        shared[:, 12:13] = history_norm.asinh().to(shared.dtype)
        shared[:, 13:14] = aggregate.asinh().to(shared.dtype)
    elif arm == MATCH:
        fallback = torch.zeros_like(history_phase)
        fallback[:, 0] = 1
        vector = torch.where(has_direction, history_phase/history_norm.clamp_min(1e-10), fallback)
        query = vector*native_norm
        torch.testing.assert_close(query.norm(dim=1, keepdim=True), native_norm, atol=1e-10, rtol=1e-9)
    else:
        raise ValueError(arm)
    transformed = query.asinh().to(q.phase[SIGNED].dtype)
    if arm == MATCH:
        torch.testing.assert_close(transformed.double().sinh().norm(dim=1, keepdim=True), native_norm,
                                   atol=6e-8, rtol=7e-7)
    changed = replace(p, features=replace(field, phase=replace(q, shared=shared, phase={**q.phase, SIGNED: transformed})))
    assert changed.anchor is p.anchor and changed.raw_difference is p.raw_difference
    assert changed.features.difference is field.difference and changed.features.phase.support is q.support
    assert changed.features.phase.scale is q.scale and changed.features.x is field.x
    if describe:
        unit = (1, 2, 3, 4)
        scale = q.scale
        terms = {"phase_rms_physical": (query*scale).square().mean(unit).sqrt(),
                 "native_rms_physical": (native_phase*scale).square().mean(unit).sqrt(),
                 "changed_rms_physical": ((query-native_phase)*scale).square().mean(unit).sqrt(),
                 "history_zero_direction_fraction": (~has_direction).double().mean(unit)}
        return changed, pd.DataFrame({k: v.cpu().numpy() for k, v in terms.items()})
    return changed


def changed_eval(items, arm, scope, diagnostics):
    transformed = []
    for rows, bank, p in items:
        q, stats = substitute(p, arm, describe=True)
        summary = pd.concat((rows[["file", "domain", "panel", "rate", "input_sha256"]].reset_index(drop=True),
                             stats), axis=1)
        diagnostics.append(summary.assign(arm=arm, scope=scope))
        transformed.append((rows, bank, q))
    return transformed


def data():
    trusted(SOURCE, "folds.csv.gz")
    trusted(INITIAL, "selected_source.csv")
    common = load_common(INITIAL)
    p, y, _, _, held, opened, _ = common
    selected = pd.read_csv(INITIAL / "selected_source.csv", low_memory=False)
    previous = pd.read_csv(SOURCE / "folds.csv.gz", low_memory=False)
    table = pd.concat((previous, selected), ignore_index=True)
    assert len(table) == len(y)
    assert p.features.phase.shared.shape[1] == 34
    q = p.features.phase
    changed_shared = q.shared.clone()
    changed_shared[:, 6:8] *= 0
    changed_shared[:, 12:14] *= 0
    scrambled = replace(p, features=replace(p.features,
                        phase=replace(q, shared=changed_shared, phase={**q.phase, SIGNED: q.phase[SIGNED]*0})))
    native_free = substitute(scrambled, NATURAL).features.phase
    observed = substitute(p, NATURAL).features.phase
    assert torch.equal(native_free.shared, observed.shared)
    assert torch.equal(native_free.phase[SIGNED], observed.phase[SIGNED])
    diagnostics, packs = [], {}
    for arm in ARMS:
        train, stats = substitute(p, arm, describe=True)
        labels = ["file", "domain", "panel", "rate", "input_sha256"]
        diagnostics.append(pd.concat((table[labels],stats),axis=1).assign(arm=arm,scope="source_fit"))
        packs[arm] = (train,changed_eval(held,arm,"opened_development",diagnostics),
                            changed_eval(opened,arm,"opened_replication",diagnostics))
    pd.concat(diagnostics,ignore_index=True).to_csv(OUT/"query_invariants.csv.gz",index=False,compression=GZIP)
    return common, table, packs


def run(seed, common, table, packs):
    _, y, w, schedules, _, _, stamp = common
    root = OUT / str(seed)
    root.mkdir(exist_ok=True)
    prior = INITIAL if seed == SEED else FITTED / str(seed)
    if seed == SEED:
        draw = schedules["new_domain"]
        trusted(prior, "new_domain_schedule.csv.gz")
        sha = digest(prior / "new_domain_schedule.csv.gz")
    else:
        draw, sha = saved_schedule(prior, table)
    spec = root / "definition.json"
    write(spec,dict(code=digest(Path(__file__)),protocol=digest(HERE/"PROTOCOL.md"),source=stamp,
                    original_wide_schedule=sha,seed=seed,updates=960,
                    matched_output_point=True,matched_difference=True,arms=list(ARMS)))
    frames, transitions, fits = [], [], {}
    for arm, (source, held, opened) in packs.items():
        folder = root / arm
        fit(folder, source, y, w, draw, DIRECT, seed, digest(spec))
        evaluate(arm,source,folder,held,opened,seed,frames,transitions)
        fits[arm] = digest(folder / "receipt.json")
        print(seed,arm,"complete",flush=True)
    pd.DataFrame(frames).to_csv(root/"physical_leads.csv.gz",index=False,compression=GZIP)
    pd.concat(transitions,ignore_index=True).to_csv(root/"edges.csv.gz",index=False,compression=GZIP)
    save(root,definition=digest(spec),seed=seed,updates=960,fits=fits,new_native_denoises=0,new_confirmation_opened=0)


def summary():
    physical = []
    for seed in SEEDS:
        source = INITIAL if seed == SEED else FITTED / str(seed)
        control = CONTROL if seed == SEED else INPUT_REP / str(seed)
        physical.extend((load(source),load(control),load(OUT/str(seed))))
    raw = pd.concat(physical,ignore_index=True)
    raw = raw[raw.arm.isin((ACTUAL,REFLECTED,MOTION,BASE,*ARMS))]
    measured = file_metrics(raw)
    mixed = final_mean(measured,SEEDS)
    table = pd.concat((measured.assign(seed=lambda z:z.seed.astype(str)),mixed),ignore_index=True)
    table.to_csv(OUT/"files.csv.gz",index=False,compression=GZIP)
    table.groupby([*GROUPS[:5],"seed"])[METRICS].mean().reset_index().to_csv(OUT/"absolute.csv",index=False)
    res = stages(table,(ACTUAL,*ARMS),(ACTUAL,REFLECTED,MOTION,BASE,*ARMS),"paired.csv",output=OUT)
    for seed, block in raw.groupby("seed"):
        folder = OUT/f"actions_{seed}"
        folder.mkdir(exist_ok=True)
        action_terms(block,folder)
        save(folder,seed=int(seed))
    save(OUT,code=digest(Path(__file__)),seeds=list(SEEDS),updates=2880,
         fits={str(seed):digest(OUT/str(seed)/"receipt.json") for seed in SEEDS},
         new_native_denoises=0,new_confirmation_opened=0)
    print(res.query('domain=="numerical_cylinder" and checkpoint==480 and rate=="pooled" and seed=="mean_seed" and metric in ["mse","lag1"]')[
          ["arm","reference","metric","effect_pct","group_lo","group_hi"]].round(4).to_string(index=False))


if __name__=="__main__":
    setup()
    OUT.mkdir(exist_ok=True)
    common, table, packs = data()
    for seed in SEEDS:
        run(seed, common, table, packs)
    summary()
