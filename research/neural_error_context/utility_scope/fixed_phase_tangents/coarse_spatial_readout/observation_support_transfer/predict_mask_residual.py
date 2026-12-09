"""Apply a frozen research head to one already-issued Native trajectory per sample."""

import argparse
from pathlib import Path

import torch

from fit_dynamic import setup
from mask_robust_model import MODES, MaskResidual, derive, set_visibility


FIELDS = ("observed", "native", "history", "anchor", "rate", "valid")


def load_head(checkpoint, device):
    model = MaskResidual().to(device).eval()
    model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
    return model


@torch.inference_mode()
def correct(model, mode, packet, batch=12):
    if set(packet) != set(FIELDS):
        raise ValueError(f"The input must contain only {', '.join(FIELDS)}")
    if mode not in MODES or batch < 1:
        raise ValueError("Invalid fitted arm or batch size")
    observed = packet["observed"]
    if observed.ndim != 5 or observed.shape[1:] != (2, 20, 32, 64) or len(observed) == 0:
        raise ValueError("Expected a nonempty B×2×20×32×64 observed velocity tensor")
    for key in ("observed", "native", "history", "anchor"):
        value = packet[key]
        if value.shape != observed.shape or value.dtype != torch.float32 or not torch.isfinite(value).all():
            raise ValueError(f"Invalid shape, precision or values in {key}")
    valid, rate = packet["valid"], packet["rate"]
    if valid.shape != observed[:, 0].shape or valid.dtype != torch.bool:
        raise ValueError("Past validity must be a Boolean B×20×32×64 tensor")
    if rate.shape != (len(observed),) or not torch.isin(rate, rate.new_tensor((1, 2))).all():
        raise ValueError("Expected one registered rate index (1 or 2) per sample")
    device = next(model.parameters()).device
    prediction = []
    for i in range(0, len(observed), batch):
        q = derive(*(packet[k][i:i + batch].to(device) for k in FIELDS))
        prediction.append(model(**set_visibility(q, mode)).cpu())
    return torch.cat(prediction)


def run():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("checkpoint", type=Path)
    cli.add_argument("input", type=Path)
    cli.add_argument("output", type=Path)
    cli.add_argument("--mode", choices=MODES, required=True)
    cli.add_argument("--device", default="cpu")
    args = cli.parse_args()
    setup()
    torch.set_num_threads(4)
    packet = torch.load(args.input, map_location="cpu", weights_only=True)
    model = load_head(args.checkpoint, args.device)
    result = correct(model, args.mode, packet)
    torch.save({"forecast": result}, args.output)


if __name__ == "__main__":
    run()
