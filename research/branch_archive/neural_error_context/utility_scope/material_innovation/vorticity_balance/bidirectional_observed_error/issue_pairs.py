"""Issue one two-sided observed-error forecast using only the actual observed history."""

import argparse
from pathlib import Path

import numpy as np
import torch

from acquire_poitiers import sha_file, write
from fit_dictionary import STEPS, packet
from fit_pair_correction import OUT, ROOT, load
from fit_pairs import AUX, auxiliary
from issue_conditioned import ContextIssuer
from issue_forecast_stress import audit
from pair_model import ARMS, predict, prepare
from run_innovations import read_json
from train_prefix import configure


class TwoSidedIssuer(ContextIssuer):
    def __init__(self, fold, seed, arm, step):
        super().__init__(fold, ("expert_aligned",))
        directory = OUT / str(seed)
        path = directory / str(fold) / arm
        assert sha_file(path / "receipt.json") == read_json(directory / "receipt.json")["fits"][f"{fold}/{arm}"]
        self.head = load(path, step)
        self.auxiliary = auxiliary(fold, read_json(AUX / "receipt.json"))
        self.arm = arm
        self.forecast_weights.update(
            pair_issuer=sha_file(__file__), pair_model=sha_file(ROOT / "pair_model.py"),
            observed_pairs=sha_file(ROOT / "observed_pairs.py"), pair_head=sha_file(path / f"step{step}.pt"),
            forward_backtest=sha_file(AUX / str(fold) / "forward/prefix.pt"),
            backward_backtest=sha_file(AUX / str(fold) / "backward/prefix.pt"),
        )

    @torch.inference_mode()
    def field(self, panel, captured):
        data = self.prepare_fields(panel, captured)
        scale = tuple(data.past.new_tensor(self.standard[k]) for k in ("center", "scale"))
        item, p = packet(data, scale, None, self.context_heads["expert_aligned"])
        inputs = prepare(item, p, panel.data["x"], self.auxiliary)
        return predict(self.head, inputs, self.arm)[0].cpu()


def checked_audit(model, args):
    active = {}

    def record(module, unused):
        active.update((id(p), p.numel()) for p in module.parameters(recurse=False))

    observer = torch.nn.modules.module.register_module_forward_pre_hook(record)
    try:
        args.role = "measured"
        directory = ROOT / "online"
        audit(model, args, directory)
    finally:
        observer.remove()
    backbone = {id(p) for p in model.network.parameters()}
    learned = {id(p) for p in model.head.parameters()}
    aux = {id(p) for net in model.auxiliary.values() for p in net.parameters()}
    assert learned.isdisjoint(backbone | aux) and (learned | aux) <= set(active)

    def count(keys):
        return sum(active[k] for k in keys if k in active)

    name = f"{args.role}_{args.seed}_{args.arm}_{args.step}"
    location = directory / name
    write(directory / f"{name}_active_parameters.json", dict(
        total=sum(active.values()), native=count(backbone), corrector_trainable=count(learned),
        frozen_auxiliary=count(aux), measurement="unique parameter tensors of modules called in the audit",
        online_receipt_sha256=sha_file(location / "receipt.json"),
    ))


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--seed", type=int, choices=(42, 7, 109), default=42)
    cli.add_argument("--rate", type=int, choices=(1, 2))
    cli.add_argument("--fold", type=int, choices=(0, 1, 2), default=0)
    cli.add_argument("--step", type=int, choices=STEPS, default=480)
    cli.add_argument("--arm", choices=ARMS, default=ARMS[0])
    cli.add_argument("--input", type=Path)
    cli.add_argument("--output", type=Path)
    cli.add_argument("--audit", action="store_true")
    a = cli.parse_args()
    if not a.audit and (a.input is None or a.output is None or a.output.exists() or a.rate is None):
        cli.error("Supply one observed window, its sampling cadence, and an unused output path.")
    configure()
    torch.backends.cuda.matmul.allow_tf32 = False
    model = TwoSidedIssuer(a.fold, a.seed, a.arm, a.step)
    if a.audit:
        checked_audit(model, a)
        return
    x = np.load(a.input, allow_pickle=False)
    if x.shape != (2, 20, 32, 64) or not np.isfinite(x).all():
        cli.error("Expected a finite physical velocity array shaped (2, 20, 32, 64).")
    history = torch.as_tensor(x, dtype=torch.float32, device="cuda").unsqueeze(0)
    forecast = model.correct(history, a.rate, *model.single_issue(history, a.rate))
    with a.output.open("xb") as result:
        np.save(result, forecast[0].numpy(), allow_pickle=False)


if __name__ == "__main__":
    main()
