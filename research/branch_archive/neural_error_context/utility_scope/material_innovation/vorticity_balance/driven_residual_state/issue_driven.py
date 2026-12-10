"""Issue one 20-frame driven-state forecast from a lawful 20-frame observation."""

import argparse
from pathlib import Path

from fit_driven import OUT, restore

import numpy as np
import torch

from acquire_poitiers import sha_file
from driven_state import ARMS, predict
from edge_state import packet
from fit_dictionary import packet as expert_packet
from fit_horizon_state import verify
from frozen_blend import blend, weights
from issue_prospective_band import TIMES
from issue_support_state import StateIssuer
from regime_data import HISTORY
from train_prefix import configure


class DrivenIssuer(StateIssuer):
    def __init__(self, fold, medium, arm, seed, budget, step):
        super().__init__(fold, "signed_state", 240, None, None, medium == "piv")
        run = OUT / f"{seed}_{budget}"
        path = run / str(fold) / arm
        assert verify(run)["fits"][f"{fold}/{arm}"] == sha_file(path/"receipt.json")
        self.state = restore(path, step)
        self.arm, self.medium = arm, medium
        self.coefficients = weights()

    @torch.inference_mode()
    def field(self, panel, captured):
        x = panel.data["x"]
        refs = panel.data["refs"]
        meta = panel.data["rows"].assign(medium=self.medium, fold=self.fold)
        inputs = self.prepare_fields(panel, captured)
        stats = tuple(x.new_tensor(self.standard[k]) for k in ("center", "scale"))
        inputs, expert = expert_packet(inputs, stats, None, self.context_heads["expert_aligned"])
        p = expert if self.measured else self.frozen.replay(inputs)[1]
        h, b = refs[HISTORY], refs["native"]
        fixed = blend(self.coefficients, h, p, meta)
        data = packet(x, b, h, p, fixed, x.new_tensor(meta.rate.to_numpy()), captured, self.short)
        return predict(self.state, data, self.arm)[0].cpu()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--medium", choices=("piv","cfd"), required=True)
    parser.add_argument("--rate", type=int, choices=(1,2), required=True)
    parser.add_argument("--fold", type=int, choices=(0,1,2), default=0)
    parser.add_argument("--arm", choices=ARMS, default=ARMS[0])
    parser.add_argument("--seed", type=int, choices=(42,7,109), default=42)
    parser.add_argument("--budget", type=int, choices=(240,480), default=240)
    parser.add_argument("--step", type=int, choices=(120,240,480), default=240)
    args = parser.parse_args()
    observed = np.load(args.input, allow_pickle=False)
    if observed.shape != (2,20,32,64) or not np.isfinite(observed).all() or args.output.exists():
        parser.error("Supply a finite physical 20-frame velocity array and an unused output.")
    if args.step > args.budget:
        parser.error("Supply a checkpoint present in the fitted budget.")
    configure()
    torch.backends.cuda.matmul.allow_tf32 = False
    x = torch.as_tensor(observed, device="cuda", dtype=torch.float32).unsqueeze(0)
    model = DrivenIssuer(args.fold,args.medium,args.arm,args.seed,args.budget,args.step)
    value = model.correct(x,args.rate,*model.single_issue(x,args.rate))
    engine = model.engine.spatial.engine
    assert engine.steps == TIMES and engine.reference.denoises == 4
    assert value.shape == x.shape and value.isfinite().all()
    with args.output.open("xb") as f:
        np.save(f,value[0].numpy(),allow_pickle=False)
    print("Issued 20 future physical velocity frames with four Native denoises.")


if __name__ == "__main__":
    main()
