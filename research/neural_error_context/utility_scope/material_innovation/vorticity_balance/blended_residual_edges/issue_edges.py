"""Issue a frozen-blend residual correction from one observed 20-frame window."""

import argparse
from pathlib import Path

import numpy as np
import torch

from acquire_poitiers import sha_file
from edge_state import ARMS, packet, predict
from fit_dictionary import packet as expert_packet
from fit_edges import OUT, STEPS, load
from fit_horizon_state import verify
from frozen_blend import blend, weights
from issue_prospective_band import TIMES
from issue_support_state import StateIssuer
from regime_data import HISTORY
from train_prefix import configure


class EdgeIssuer(StateIssuer):
    def __init__(self, fold, medium, arm, seed, step):
        measured = medium == "piv"
        # Reuse the previously verified measurement and numerical upstream issuance paths.
        super().__init__(fold, "signed_state", 240, None, None, measured)
        folder = OUT / str(seed) / str(fold) / arm
        assert verify(OUT / str(seed))["fits"][f"{fold}/{arm}"] == sha_file(folder / "receipt.json")
        self.state = load(folder, step)
        self.arm = arm
        self.medium = medium
        self.coefficients = weights()

    @torch.inference_mode()
    def field(self, panel, captured):
        refs = panel.data["refs"]
        x, h, b = panel.data["x"], refs[HISTORY], refs["native"]
        rows = panel.data["rows"].assign(medium=self.medium, fold=self.fold)
        raw = self.prepare_fields(panel, captured)
        stats = tuple(x.new_tensor(self.standard[k]) for k in ("center", "scale"))
        legal, expert = expert_packet(raw, stats, None, self.context_heads["expert_aligned"])
        p = expert if self.measured else self.frozen.replay(legal)[1]
        point = blend(self.coefficients, h, p, rows)
        case = packet(x, b, h, p, point, x.new_tensor(rows.rate.to_numpy()), captured, self.short)
        return predict(self.state, case, self.arm)[0].cpu()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--medium", choices=("piv", "cfd"), required=True)
    p.add_argument("--rate", type=int, choices=(1, 2), required=True)
    p.add_argument("--fold", type=int, choices=(0, 1, 2), default=0)
    p.add_argument("--arm", choices=ARMS, default=ARMS[0])
    p.add_argument("--seed", type=int, choices=(42, 7, 109), default=42)
    p.add_argument("--step", type=int, choices=STEPS, default=STEPS[-1])
    a = p.parse_args()
    v = np.load(a.input, allow_pickle=False)
    if v.shape != (2, 20, 32, 64) or not np.isfinite(v).all() or a.output.exists():
        p.error("Supply finite observed velocities shaped (2, 20, 32, 64) and an unused output.")
    configure()
    torch.backends.cuda.matmul.allow_tf32 = False
    model = EdgeIssuer(a.fold, a.medium, a.arm, a.seed, a.step)
    x = torch.as_tensor(v, dtype=torch.float32, device="cuda").unsqueeze(0)
    pred = model.correct(x, a.rate, *model.single_issue(x, a.rate))
    reference = model.engine.spatial.engine
    assert reference.steps == TIMES and reference.reference.denoises == 4
    assert pred.shape == x.shape and pred.isfinite().all()
    with a.output.open("xb") as f:
        np.save(f, pred[0].numpy(), allow_pickle=False)
    print("Issued 20 future fields with four Native denoises.")


if __name__ == "__main__":
    main()
