"""Read intermediate clean fields from one original DiPred rollout."""
import hashlib
import json

import torch

from flow import CHECKPOINT, Native, sha
from .data import ROOT


def sample_seed(repeat, file, origin, window):
    key = f"dipred/{repeat}/{file}/{origin}/{window}".encode()
    return int.from_bytes(hashlib.sha256(key).digest()[:4], "little")


class SingleDiffusion:
    def __init__(self, native=None):
        self.native = Native() if native is None else native

    def draw(self, h, seeds=None, capture=False):
        # Zero start is the existing autonomous baseline. Noise repeats call the
        # original sampler per trajectory so results do not depend on batch layout.
        if seeds is not None and len(seeds) != len(h):
            raise ValueError("one independently registered noise seed per trajectory")
        module = self.native.net
        normalized = (h.contiguous() - self.native.mean) / self.native.std
        clean = []
        def observe(net, args, output):
            clean.append(output)
        hook = module.net.register_forward_hook(observe) if capture else None
        try:
            if seeds is None:
                out = module.rollout(normalized, sign=0)
            else:
                out = torch.cat([module.rollout(row[None], seed=int(seed), sign=1)
                                 for row, seed in zip(normalized, seeds)])
        finally:
            if hook is not None:
                hook.remove()
        scale, mean = self.native.std, self.native.mean
        b = out * scale + mean
        differences = []
        if capture:
            if seeds is None:
                if len(clean) != 4:
                    raise RuntimeError("the frozen denoiser schedule changed")
                ordered = clean
            else:
                if len(clean) != len(h) * 4:
                    raise RuntimeError("unexpected denoiser calls")
                ordered = [torch.cat(clean[i::4]) for i in range(4)]
            # Differences in physical velocity. Initial noise is a sampler state.
            differences = [(z - ordered[-1]) * scale for z in ordered[:-1]]
        return b, differences


@torch.inference_mode()
def audit():
    import h5py
    import numpy as np
    from flow import fields, records, RAW
    runner = SingleDiffusion()
    rows = [dict(r, start=0) for r in records("development")[:2]]
    x = fields(rows, 0, 20)
    labels, sample_counts = [], []
    def count(net, args, out):
        labels.append(args[1].tolist())
        sample_counts.append(len(out))
    hook = runner.native.net.net.register_forward_hook(count)
    result = {}
    try:
        for name, seeds in [("historical_zero", None), ("single_gaussian", [21, 33])]:
            labels.clear()
            sample_counts.clear()
            b, updates = runner.draw(x, seeds, capture=True)
            observed = sum(sample_counts)
            schedule = [v[0] for v in labels]
            if seeds is None:
                ref = runner.native(x)
            else:
                ref = torch.cat([runner.native.net.rollout(
                    ((row[None]-runner.native.mean)/runner.native.std).contiguous(),
                    seed=s, sign=1) for row, s in zip(x, seeds)]) * runner.native.std + runner.native.mean
            delta = (b - ref).abs().max().item()
            assert observed == 4 * len(x) and schedule == [99, 66, 33, 0] * (1 if seeds is None else len(x))
            assert delta == 0 and len(updates) == 3
            result[name] = dict(members=1, physical_frames_per_member=20, sample_network_calls=observed//len(x),
                                timestep_labels=schedule[:4], max_diff_vs_original=delta,
                                intermediates_rms=[q.square().mean().sqrt().item() for q in updates])
        with h5py.File(RAW / rows[0]['file']) as f:
            dt = float(np.diff(f['t'][:]).mean())
        result.update(checkpoint_sha256=sha(CHECKPOINT), dt_seconds=dt, resolution=[32,64],
                      sampler="original four-step deterministic update conditional on initial noise; no guidance or stepwise noise",
                      historical_call="flow.Native -> DynamicsDiffusion20.rollout(sign=0)",
                      source="flow.py and reliability/networks.py; archive distinction: member_seeds belongs to the separate ensemble protocol")
    finally:
        hook.remove()
    path = ROOT / 'results/single_diffusion_calls.json'
    path.write_text(json.dumps(result, indent=2) + '\n')
    print(path.read_text(), flush=True)


if __name__ == "__main__":
    audit()
