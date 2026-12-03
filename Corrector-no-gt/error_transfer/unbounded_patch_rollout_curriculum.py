"""Spend an equal denoiser budget on a wider range of autonomous history ages."""
import argparse
import json
from collections import Counter

from flow import Native
from .data import Episodes, ROOT
from .gated_patch_state import build
from .train_signed_field import R, partitions, plan, train
from .unbounded_patch_point import UnboundedPointControl
from .unbounded_patch_state import UnboundedPatchState

TAG = "unbounded_patch_rollout_curriculum"
ARMS = {
    "spatial_short": ("short", "free_spatial", UnboundedPatchState),
    "spatial_late": ("late", "free_spatial", UnboundedPatchState),
    "point_late": ("late", "free_point", UnboundedPointControl),
    "wide_simple_late": ("late", "wide_simple", build),
}


def schedule_pair(dataset, seed):
    base = plan(dataset, seed)
    late_burns = [burn for _, burn, _ in base]
    # Preserve the one-window stage and the depth of every supervised update.
    for start in range(60, len(base), 12):
        group = range(start, start + 8)
        target = min(32, sum(late_burns[i] for i in group))
        if target < 20:
            continue
        reshuffled = target - late_burns[start]
        late_burns[start] = target
        for donor in reversed(range(start + 1, start + 8)):
            used = min(reshuffled, late_burns[donor])
            late_burns[donor] -= used
            reshuffled -= used
        assert reshuffled == 0
    short, late = [], []
    for (old_rows, burn, depth), late_burn in zip(base, late_burns):
        # Keep the measured starting crop identical in the two curricula.
        required = 20 * (1 + max(burn, late_burn) + depth)
        rows = []
        for r in old_rows:
            last = dataset.arrays[r["file"]].shape[1] - required
            assert last >= 0
            rows.append(dict(r, start=min(r["start"], last // 4 * 4)))
        short.append((rows, burn, depth))
        late.append((rows, late_burn, depth))
    for depth in (1, 2, 3):
        original = sum(burn + depth for _, burn, d in base if d == depth)
        assert original == sum(burn + depth for _, burn, d in late if d == depth)
    assert max(late_burns) >= 20
    return dict(short=short, late=late)


def paths(label):
    def artifacts(_, seed):
        stem = f"{TAG}_{label}_{seed}"
        return ROOT / "weights" / f"{stem}.pt", ROOT / "weights" / f"{stem}_resume.pt", R / f"{stem}_curve.csv"
    return artifacts


def main(seed, labels):
    native = Native()
    fit, held = partitions(Episodes("dipred", "fit"))
    schedules = schedule_pair(fit, seed)
    audit = {
        key: dict(burn_updates=dict(sorted(Counter(burn for _, burn, _ in sequence).items())),
                  sample_denoiser_calls=sum(4 * len(rows) * (burn + depth) for rows, burn, depth in sequence))
        for key, sequence in schedules.items()
    }
    label = f"{TAG}_{seed}_schedule.json"
    (R / label).write_text(json.dumps(audit, indent=2) + "\n")
    print(audit, flush=True)
    for option in labels:
        mode, arm, factory = ARMS[option]
        train(native, fit, held, schedules[mode], arm, seed, factory, paths(option))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--arms", nargs="+", choices=ARMS, default=tuple(ARMS))
    args = parser.parse_args()
    main(args.seed, args.arms)
