"""Verified original feedback fields and chronological Native releases."""

from collections import defaultdict
from shutil import copyfile
from types import SimpleNamespace

import h5py
import numpy as np
import torch

from research.corrector.run import sha
from research.corrector_incremental_structure.teachers import full_teacher
from research.corrector_residual_feedback.data import LABELS, guard, write_tensor
from research.corrector_residual_feedback.model import base, predict
from research.corrector_spacetime_optimization.data import Study as OriginalStudy
from research.corrector_spacetime_validation.fit import atomic_json
from research.corrector_window_study.data import read_json, tensor_sha

from .protocol import CACHE, FEEDBACK, OUT, ROOT, TRANSFER


class Study(OriginalStudy):
    def __init__(self, raw):
        for role in ("train", "development"):
            name = f"native_{role}.json"
            destination = OUT / name
            if destination.exists():
                assert sha(destination) == sha(FEEDBACK / name)
            else:
                copyfile(FEEDBACK / name, destination)
        super().__init__(OUT, CACHE, raw)

    def historical(self):
        frozen = guard(OUT)
        origin = FEEDBACK / "native_test.json"
        path = OUT / origin.name
        record = read_json(origin)
        atomic_json(path, dict(record, test_freeze_sha256=sha(OUT / "FROZEN.json")))
        assert frozen["prior_test_manifest_blob"] == self.prior["prior_test_manifest_blob"]
        return self.get("test")[0]


@torch.inference_mode()
def assemble(study, rows, original, scope):
    provider = study.triplets.source
    existing = {}
    for index, case in enumerate(original.cases):
        key = case["file"], case["start"]
        existing[key] = original.x[index], original.p[index]
        existing[key[0], key[1]-20] = original.previous_x[index], original.previous_p[index]
    groups = defaultdict(list)
    for row in rows:
        groups[row["file"]].append(row)
    cache = CACHE / "native"
    cache.mkdir(exist_ok=True)
    prior_cache = CACHE.parent / TRANSFER.name / "expanded_native"
    labels = []

    def capture(_, args):
        if not labels:
            assert not torch.count_nonzero(args[0])
        assert args[0].shape[0] == 1
        labels.append(int(args[1].item()))

    hook = provider.backbone.net.register_forward_pre_hook(capture)
    records, cases = [], {}
    try:
        for file, group in groups.items():
            left = min(r["start"] for r in group) - 20
            right = max(r["start"] for r in group) + 40
            with h5py.File(provider.raw / file, "r") as h:
                array = np.stack([h[c][left:right, ::2, ::2] for c in ("u", "v")]).astype(np.float32)
            field = torch.from_numpy(array).to(original.p.device)
            assert field.shape == (2, right-left, 32, 64) and torch.isfinite(field).all()
            for start in sorted({r["start"]+shift for r in group for shift in (-20, 0)}):
                key = file, start
                observed = field[:, start-left:start-left+20].contiguous()
                signature = dict(backbone=provider.identity, x=tensor_sha(observed), labels=LABELS, noise="zero")
                path = cache / f"{file}_{start}.pt"
                old = prior_cache / path.name
                if key in existing:
                    previous, native = existing[key]
                    assert torch.equal(previous, observed)
                    source = "original"
                else:
                    choice = path if path.is_file() and path.with_suffix(".json").is_file() else old
                    if scope != "development_extended" and choice == old:
                        choice = path
                    if choice.is_file() and choice.with_suffix(".json").is_file():
                        proof = read_json(choice.with_suffix(".json"))
                        assert signature == proof["signature"] and sha(choice) == proof["file_sha256"]
                        native = torch.load(choice, map_location=field.device, weights_only=True)
                        source = "reused_release"
                    else:
                        labels.clear()
                        mean, std = (study.norm[k] for k in ("mean", "std"))
                        native = (provider.backbone.rollout((observed[None]-mean)/std, seed=500000, sign=0)*std+mean)[0]
                        assert labels == LABELS
                        write_tensor(path, native.cpu())
                        atomic_json(path.with_suffix(".json"), dict(signature=signature, file_sha256=sha(path)))
                        source = "new_release"
                    existing[key] = observed, native
                assert native.shape == observed.shape and torch.isfinite(native).all()
                records.append(dict(file=file, start=start, observed=signature["x"], forecast=tensor_sha(native), source=source))
            for row in group:
                start = row["start"]
                observed, native = existing[file, start]
                previous, previous_native = existing[file, start-20]
                target = field[:, start-left+20:start-left+40]
                cases[file, start] = observed, native, target, previous, previous_native
    finally:
        hook.remove()
    fields = zip(*(cases[r["file"], r["start"]] for r in rows))
    atomic_json(OUT / f"native_releases_{scope}.json",
                dict(denoising=LABELS, noise="zero", backbone=provider.identity, releases=records))
    return SimpleNamespace(cases=rows, **{k: torch.stack(v) for k, v in zip(("x", "p", "y", "previous_x", "previous_p"), fields)})


@torch.inference_mode()
def deployed_history(study, data):
    net, digest = full_teacher(study, data.p.device)
    previous = predict(net, base(data.previous_x, data.previous_p, study.norm), study.cfg["external_rms"])
    return previous, digest
