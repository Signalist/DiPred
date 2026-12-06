"""Single-issue inference for a selected observation-coverage head."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

from cadence_data import Context, Issue
from episode_data import Support
from issue_leads import LeadIssue
from kinematics_data import device, digest
from observation_profile import observed_ctx, profile
from readout_data import frozen_state
from score_leads import model
from strong_center import frozen_center


class ProfileReadout(nn.Module):
    def __init__(self, head, mode, bank):
        super().__init__()
        self.head = head
        self.mode = "coverage" if mode == "history" else mode
        self.reference = dict(banks=bank["banks"],
                              normalization=bank["activity" if mode == "activity" else "coverage"])

    def forward(self, context, local, scale, ignored_rank):
        extra = profile(context, self.mode, self.reference)
        return self.head(observed_ctx(context, extra), local, scale, 0)


class CoverageIssue(LeadIssue):
    def __init__(self, registered_fit):
        device()
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cuda.matmul.allow_tf32 = False
        self.native = Issue("strong")
        self.context = Context()
        self.history = frozen_center()
        self.centre_residual = frozen_state()
        self.support = Support()
        head, _ = model(registered_fit, "prefix")
        note = json.loads((registered_fit / "profile.json").read_text())
        selection = registered_fit.parent / "selection.json"
        assert note["selection"] == digest(selection)
        bank_path = registered_fit.parent / "observed_banks.pt"
        assert json.loads(selection.read_text())["banks"] == digest(bank_path)
        self.readout = ProfileReadout(head, note["feature"], torch.load(bank_path, map_location="cuda"))
        self.arm = "history_query" if note["feature"] == "history" else "prefix"
        self.denoises = 0


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("fit", type=Path)
    p.add_argument("observed", type=Path)
    p.add_argument("forecast", type=Path)
    args = p.parse_args()
    handler = CoverageIssue(args.fit)
    x = torch.as_tensor(np.load(args.observed, allow_pickle=False), dtype=torch.float32, device="cuda")
    result = handler(x)
    np.save(args.forecast, result.cpu().numpy())
