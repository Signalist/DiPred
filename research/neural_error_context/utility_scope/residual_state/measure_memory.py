"""Measure actual correction-state terms and causal, same-weight interventions."""
import argparse
from pathlib import Path

import pandas as pd
import torch

from causal_state import HERE, ARMS, BASE_ARMS, state_inputs
from direction_data import device, load, physical, file_hash
from fit_cadence import VALID, IDS
from run_state import scoring_program
from strong_center import centered


def rms(tile):
    return (tile.square().mean((2, 3, 4))).sqrt()


@torch.inference_mode()
def run(folder, seeds, steps, arms, strong=False):
    device()
    torch.backends.cudnn.allow_tf32 = True
    models, weights = scoring_program().models(folder, seeds, steps, arms)
    result = []
    decay = []
    for role in VALID:
        pack = centered(role) if strong else load(role)
        for start in range(0, len(pack["meta"]), 16):
            sel = slice(start, start + 16)
            data = {name: pack[name][sel].cuda() for name in ("h", "y", "mag", "odd", "u", "unit")}
            base = physical(data["h"])
            target = physical(data["y"])
            truth_residual = target - base
            base_err = truth_residual.square().mean((1, 3, 4))
            positions = range(start, min(start + 16, len(pack["meta"])))
            for (arm, s), model in models.items():
                args = state_inputs(data, slice(None), arm)
                for mode in ("fit", "fixed_gate", "reset"):
                    if mode == "reset" and not arm.endswith(("_carry", "_fixed")):
                        continue
                    model.temporal_mode = mode
                    corr, gate, force = model(*args, return_state=True)
                    previous = torch.cat((torch.zeros_like(corr[:, :1]), corr[:, :-1]), 1)
                    memory = (1 - gate) * previous if arm.endswith(("_carry", "_fixed")) and mode != "reset" else torch.zeros_like(corr)
                    newly_added = gate * force
                    err = float((corr - memory - newly_added).abs().max())
                    assert err < 1e-6, (arm, mode, err)
                    p = physical(corr)
                    e = p - truth_residual
                    energy = p.square().mean((1, 3, 4))
                    alignment = (p * truth_residual).mean((1, 3, 4))
                    mse = e.square().mean((1, 3, 4))
                    assert torch.allclose(mse, base_err + energy - 2 * alignment, atol=1e-7, rtol=1e-6)
                    fields = [mse, base_err, energy, alignment, gate.mean((2, 3, 4)),
                              rms(memory), rms(newly_added), rms(corr)]
                    stats = torch.stack(fields, -1).cpu().numpy()
                    inc1 = e.diff(dim=2).square().mean((1, 2, 3, 4)).cpu().numpy()
                    inc4 = (e[:, :, 4:] - e[:, :, :-4]).square().mean((1, 2, 3, 4)).cpu().numpy()
                    wobble = p.diff(dim=2).square().mean((1, 2, 3, 4)).cpu().numpy()
                    for i, j in enumerate(positions):
                        r = pack["meta"][j]
                        paths = dict(r, seed=s, arm=arm, mode=mode)
                        for k, quantities in enumerate(stats[i]):
                            info = dict(zip(("mse", "H", "energy", "alignment", "gate",
                                             "retained_rms", "forcing_rms", "correction_rms"),
                                            map(float, quantities)))
                            result.append(dict(paths, lead=k + 1, **info))
                        decay.append(dict(paths, lag1=inc1[i], lag4=inc4[i], delta_lag1=wobble[i]))
    r = pd.DataFrame(result)
    d = pd.DataFrame(decay)
    assert not r.duplicated(IDS + ["seed", "arm", "mode", "lead"]).any()
    r.to_csv(folder / "memory_leads.csv.gz", index=False)
    d.to_csv(folder / "memory_windows.csv.gz", index=False)
    k = ["role", "domain", "rate", "seed", "arm", "mode", "file"]
    stats = r.groupby(k)[["mse", "H", "energy", "alignment", "gate", "retained_rms", "forcing_rms", "correction_rms"]].mean()
    more = d.groupby(k)[["lag1", "lag4", "delta_lag1"]].mean()
    t = stats.join(more, validate="one_to_one")
    t.to_csv(folder / "memory_files.csv.gz")
    t.groupby(level=k[:-1]).mean().to_csv(folder / "memory_domains.csv")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--steps", type=int, default=1800)
    p.add_argument("--seeds", nargs="+", type=int, default=[42])
    p.add_argument("--arms", nargs="+", choices=ARMS, default=BASE_ARMS)
    p.add_argument("--strong", action="store_true")
    p.add_argument("--out", type=Path, default=HERE / "screen")
    a = p.parse_args()
    run(a.out, a.seeds, a.steps, a.arms, a.strong)
