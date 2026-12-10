"""Issue the true history control or one frozen native trajectory."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from cadence_data import Native, acquire
from direction_data import physical
from episode_data import Support, observed_stats
from history_basis import XOnlyCenter, array_cross, geometry, lead_query, native_defaults, static_context
from issue_leads import LeadIssue
from kinematics_data import device, digest
from score_leads import model


def load_fit(folder):
    index = json.loads((folder / "pipeline.json").read_text())
    assert index["selection"] == digest(folder.parent / "selection.json")
    net, sha = model(folder, "prefix")
    assert index["weight"] == sha
    return net, index["arm"]


class MatchedIssue:
    def __init__(self, folder):
        device()
        native_defaults()
        self.readout, self.arm = load_fit(folder)
        assert self.arm in ("native_query", "history_query")
        self.history = XOnlyCenter()
        self.backbone = Native() if self.arm == "native_query" else None
        self.support = Support()
        self.denoises = 0

    @torch.inference_mode()
    def __call__(self, x):
        x = x[None] if x.ndim == 4 else x
        if x.ndim != 5 or x.shape[1:] != (2, 20, 32, 64) or not x.isfinite().all():
            raise ValueError("expected finite [N,2,20,32,64] physical velocity")
        x = x.contiguous()
        c, h, libs, scale = self.history(x)
        u, v, _ = geometry(c, h, libs)
        cross = array_cross(observed_stats(x, self.support)["cross"], len(x))
        context = static_context(x, c, h, libs, cross, (u, v), scale)
        forecast = None
        self.denoises = 0
        if self.backbone is not None:
            forecast, _, _, self.denoises = acquire(self.backbone, x)
            assert self.denoises == 4 * len(x)
        query = lead_query(x, c, h, libs, (u, v), scale, forecast)
        z, _ = self.readout(context, query, scale, 0)
        return physical(c + z[..., 0, None] * u + z[..., 1, None] * v)


class MaskedPrefix(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, context, local, scale, ignored_rank):
        return self.model(F.pad(context, (0, 4)), local, scale, 0)


class LegacyMaskedIssue(LeadIssue):
    def __init__(self, folder):
        device()
        native_defaults()
        net, arm = load_fit(folder)
        assert arm == "legacy_masked"
        reference = Path(__file__).resolve().parent.parent / "lead_conditioned" / "screen"
        super().__init__(reference, "all", 42, "prefix")
        self.readout = MaskedPrefix(net)
        self.arm = "history_query"


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("fit", type=Path)
    p.add_argument("observed", type=Path)
    p.add_argument("forecast", type=Path)
    args = p.parse_args()
    name = json.loads((args.fit / "pipeline.json").read_text())["arm"]
    method = LegacyMaskedIssue if name == "legacy_masked" else MatchedIssue
    handler = method(args.fit)
    x = torch.as_tensor(np.load(args.observed, allow_pickle=False), dtype=torch.float32, device="cuda")
    result = handler(x)
    np.save(args.forecast, result.cpu().numpy())
