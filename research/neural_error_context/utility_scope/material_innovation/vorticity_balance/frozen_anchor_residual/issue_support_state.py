"""Issue one physical 20-frame forecast with the fixed-strong support-state corrector."""

import argparse
from pathlib import Path

import numpy as np
import torch

from acquire_poitiers import sha_file
from extend_mixed_budget import OUT as NUMERICAL_BUDGET
from fit_crossfit_experts import NAMES as NUMERICAL_MEMBERS, OUT as NUMERICAL_EXPERTS, SEEDS
from fit_dictionary import packet
from fit_horizon_state import verify
from fit_initial_seed import prediction as issue_first, restore as load_first
from fit_medium_transfer import Panel
from fit_operator import predict as issue_direct, restore as load_direct
from fit_pairs import AUX, auxiliary
from fit_support_state import ARMS, OUT, STEPS, restore
from frozen_reference import FrozenReference, reference_receipts
from initial_seed import features as first_features
from issue_conditioned import ContextIssuer
from issue_numeric_seed import OUT as NUMERICAL_FIRST, bind as bind_numerical
from issue_prospective_band import TIMES
from local_context_operator import observed_features, query_features
from regime_data import HISTORY
from run_innovations import read_json
from support_state import make_state, predict
from train_prefix import configure


class StateIssuer(ContextIssuer):
    def __init__(self, fold, arm, step, dx, dy, measured):
        super().__init__(fold, ("expert_aligned",))
        fits = OUT / "42"
        folder = fits / str(fold) / arm
        assert verify(fits)["fits"][f"{fold}/{arm}"] == sha_file(folder / "receipt.json")
        self.state = restore(folder, step)
        self.frozen = FrozenReference(fold, reference_receipts()[0])
        self.short = auxiliary(fold, verify(AUX))["forward"]
        self.arm, self.dx, self.dy, self.measured = arm, dx, dy, measured
        self.forecast_weights.update(self.frozen.weights)
        self.forecast_weights["support_state"] = sha_file(folder / f"step{step}.pt")
        if not measured:
            parent = NUMERICAL_EXPERTS / "42"
            receipts = read_json(parent / "receipt.json")["outer_models"]
            self.numerical_direct = []
            for name in NUMERICAL_MEMBERS:
                key = f"{fold}/{name}"
                source = (parent / "outer" if name == "middle_signed" else NUMERICAL_BUDGET) / key
                assert sha_file(source / "receipt.json") == receipts[key]
                self.numerical_direct.append(load_direct(source, 960))
                self.forecast_weights[f"numerical_{name}"] = sha_file(source / "step960.pt")
            first = NUMERICAL_FIRST / str(fold) / "outer"
            assert sha_file(first / "receipt.json") == read_json(NUMERICAL_FIRST / "receipt.json")["fits"][f"{fold}/outer"]
            self.numerical_first = load_first(first, 480)
            self.forecast_weights["numerical_initial"] = sha_file(first / "step480.pt")

    @torch.no_grad()
    def forecasts(self, x, rate):
        if self.measured:
            return super().forecasts(x, rate)
        shared, sides = self.engine(x, rate)
        native = shared["native"].to(x)
        history, complete = (
            torch.stack([sides[str(seed)][name] for seed in SEEDS]).mean(0).to(x)
            for name in ("strict_full", "full")
        )
        return native, history, complete

    @torch.inference_mode()
    def bind(self, x, rate, legal, meta):
        if self.measured:
            return super().bind(x, rate, legal, meta)
        native, history, complete = legal
        past = observed_features(x, self.helper)
        forecast = query_features(x, complete, history, native, x.new_full((len(x),), rate))
        source = dict(c=complete, features=(*past, *forecast))
        direct = torch.stack([issue_direct(net, source, list(range(len(x))), "solve_aligned")
                              for net in self.numerical_direct], dim=1).mean(1).to(x)
        data = bind_numerical(x, history, native, direct, None, meta, past)
        seed = issue_first(self.numerical_first, first_features(data, x, direct, 24972 + self.fold),
                           "seed_signed").to(x)
        return Panel("numerical", data, direct, seed)

    @torch.inference_mode()
    def prepare_state(self, panel, captured):
        x = panel.data["x"]
        refs = panel.data["refs"]
        rows = panel.data["rows"].assign(dx_m=self.dx, dy_m=self.dy)
        raw = self.prepare_fields(panel, captured)
        stats = tuple(x.new_tensor(self.standard[k]) for k in ("center", "scale"))
        legal, expert = packet(raw, stats, None, self.context_heads["expert_aligned"])
        span, orthogonal = self.frozen.replay(legal)
        return make_state(x, refs["native"], refs[HISTORY], legal, expert, span, orthogonal,
                          self.short, rows, self.measured)

    def field(self, panel, captured):
        data = self.prepare_state(panel, captured)
        return predict(self.state, data, self.arm)[0].cpu()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--medium", choices=("measured", "numerical"), required=True)
    parser.add_argument("--fold", type=int, choices=(0, 1, 2), default=0)
    parser.add_argument("--arm", choices=ARMS, default=ARMS[0])
    parser.add_argument("--step", type=int, choices=STEPS, default=STEPS[-1])
    parser.add_argument("--rate", type=int, choices=(1, 2), required=True)
    parser.add_argument("--dx", type=float, required=True)
    parser.add_argument("--dy", type=float, required=True)
    args = parser.parse_args()
    a = np.load(args.input, allow_pickle=False)
    if a.shape != (2, 20, 32, 64) or not np.isfinite(a).all():
        parser.error("Expected a finite observed velocity history of shape (2, 20, 32, 64).")
    if args.output.exists() or not np.isfinite([args.dx, args.dy]).all() or min(args.dx, args.dy) <= 0:
        parser.error("Supply an unused output path and finite positive effective grid spacings.")
    configure()
    torch.backends.cuda.matmul.allow_tf32 = False
    model = StateIssuer(args.fold, args.arm, args.step, args.dx, args.dy, args.medium == "measured")
    x = torch.as_tensor(a, dtype=torch.float32, device="cuda").unsqueeze(0)
    result = model.correct(x, args.rate, *model.single_issue(x, args.rate))
    issued = model.engine.spatial.engine
    assert issued.steps == TIMES and issued.reference.denoises == 4
    assert result.shape == x.shape and result.isfinite().all()
    with args.output.open("xb") as handle:
        np.save(handle, result[0].numpy(), allow_pickle=False)
    print(f"Issued {result.shape[2]} physical frames with {issued.reference.denoises} Native denoises.")


if __name__ == "__main__":
    main()
