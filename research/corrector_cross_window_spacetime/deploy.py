"""Publish a single direct correction and versioned historical release fields."""

from typing import NamedTuple, Optional

import torch

from research.corrector_residual_feedback.data import write_tensor
from research.corrector_residual_feedback.model import base
from research.corrector_window_study.data import tensor_sha

from .model import correction, design, historical_residual


class Cache(NamedTuple):
    version: str
    trajectory: str
    issue_frame: int
    target: tuple
    native: torch.Tensor
    historical_reference: Optional[torch.Tensor]


class Release(NamedTuple):
    forecast: torch.Tensor
    cache: Cache


class DirectPublisher:
    def __init__(self, native, head, branch, scale, version):
        assert branch in ("CR0", "CR-R", "CR-RP", "CR-E", "CR-RE")
        self.native, self.head, self.branch, self.scale, self.version = native, head, branch, scale, version
        self.head.eval().requires_grad_(False)

    @torch.inference_mode()
    def build_cache(self, observed, trajectory, issue_frame, reference=None):
        want_reference = self.branch in ("CR-RP", "CR-E", "CR-RE") if reference is None else reference
        forecast = self.native.native(observed)
        predicted = self.native.correct(base(observed, forecast, self.native.norm)) if want_reference else None
        return Cache(self.version, trajectory, issue_frame, (issue_frame, issue_frame+20), forecast, predicted)

    @torch.inference_mode()
    def issue(self, observed, trajectory, issue_frame, previous=None, earlier=None, cache_reference=False):
        if observed.shape != (1, 2, 20, 32, 64) or observed.dtype != torch.float32:
            raise ValueError("Expected a single FP32 observed velocity window.")
        if previous is not None and earlier is not None:
            raise ValueError("Supply either the previous release or the earlier observed window.")
        hist = ref = None
        if self.branch != "CR0":
            if earlier is not None:
                previous = self.build_cache(earlier, trajectory, issue_frame-20)
            if previous is None:
                raise ValueError("The previous Native release or earlier observations are required.")
            if (previous.version != self.version or previous.trajectory != trajectory or
                    previous.issue_frame != issue_frame-20 or previous.target != (issue_frame-20, issue_frame)):
                raise ValueError("Previous release does not match the issuing trajectory, version and target indices.")
            hist = historical_residual(observed, previous.native)
            ref = previous.historical_reference
        now = self.build_cache(observed, trajectory, issue_frame, reference=cache_reference)
        features = design(observed, now.native, self.native.norm, self.scale, self.branch, hist, ref)
        forecast = now.native.double() + correction(self.head, features, self.scale).double()
        return Release(forecast, now)


def save_cache(path, cache):
    value = cache._asdict()
    tensor_fields = ("native", "historical_reference")
    record = {k: v.detach().cpu() if torch.is_tensor(v) else v for k, v in value.items()}
    record["digests"] = {key: tensor_sha(record[key]) for key in tensor_fields if record[key] is not None}
    write_tensor(path, record)


def load_cache(path, device):
    value = torch.load(path, map_location=device, weights_only=True)
    signatures = value.pop("digests")
    expected = {key: tensor_sha(value[key]) for key in ("native", "historical_reference") if value[key] is not None}
    if signatures != expected:
        raise ValueError("Historical release cache failed its digest check.")
    return Cache(**value)
