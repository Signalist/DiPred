"""Assemble disjoint forecast blocks using only registered observed velocities."""

from collections import OrderedDict
import hashlib
import io
import json
import os
from pathlib import Path
import pickle
from zipfile import ZipFile

import pandas as pd
import torch
from torch.nn import functional as F

from direction_data import ISSUED, get_scope, subsets
from episode_data import Support
from issue_panel import CACHE as ACTIVITY_CACHE, RESULT as ACTIVITY_RESULT
from kinematics_data import digest, local_fit
from readout_data import FIT, VALID

HERE = Path(__file__).resolve().parent
CACHE = Path(os.environ.get("DIPRED_FAMILY_TRANSFER_CACHE", "/tmp/dipred-forecaster-family-transfer"))
FAMILIES = ("trend", "recurrent", "fforma", "transport")
CUTS = (8, 12, 16)
LEADS = 4


def transport(prefix):
    """Fit a local constant advection velocity, then sample the last observed field."""
    field = prefix[:, :, -1]
    n, _, height, width = field.shape
    velocity, _, _ = local_fit(prefix[:, :, -min(prefix.shape[2], 8):])
    shifts = velocity.permute(0, 3, 1, 2).contiguous()
    shifts = F.interpolate(shifts, (height, width), mode="bilinear", align_corners=False)
    factor = field.new_tensor([2 / (width - 1), 2 / (height - 1)])
    shifts = (shifts * factor[None, :, None, None]).permute(0, 2, 3, 1)
    y, x = torch.meshgrid(torch.linspace(-1, 1, height, device=field.device),
                          torch.linspace(-1, 1, width, device=field.device), indexing="ij")
    grid = torch.stack((x, y), dim=-1)[None]
    lead = torch.arange(1, LEADS + 1, device=field.device)
    grids = grid[:, None] - lead[None, :, None, None, None] * shifts[:, None]
    issued = F.grid_sample(field.repeat_interleave(LEADS, 0), grids.reshape(-1, height, width, 2),
                           mode="bilinear", padding_mode="border", align_corners=True)
    return issued.reshape(n, LEADS, 2, height, width).transpose(1, 2).contiguous()


class Families:
    def __init__(self):
        self.engine = Support()

    @torch.inference_mode()
    def issue(self, prefix):
        fforma, forecasts = self.engine.forecasts(prefix.contiguous())
        recurrent, trend = forecasts.unbind(dim=2)
        return torch.stack((trend, recurrent, fforma, transport(prefix)), dim=1)


def registrations(part):
    if part.startswith("canonical"):
        roles = FIT if part.endswith("fit") else VALID
        for role in roles:
            record, source = get_scope(role)
            yield ISSUED / record["cache"], record["sha"], digest(source), role
    else:
        source = ACTIVITY_RESULT / "issue.json"
        record = json.loads(source.read_text())
        yield ACTIVITY_CACHE / record["cache"], record["cache_sha"], digest(source), None


def relevant_sources():
    root = HERE.parents[1]
    files = [Path(__file__), HERE / "../support_match/evidence.py",
             HERE / "../shadow_operator/shadow_data.py", HERE / "../history_state/history.pt",
             HERE / "../history_state/transition.py", HERE / "../observed_kinematics/kinematics_data.py",
             root / "combination/multi/combine_fforma6.json"]
    from history import features
    from inspect import getfile
    files.append(Path(getfile(features)))
    return {p.name: digest(p) for p in files}


class TensorIndex(pickle.Unpickler):
    """Resolve tensor metadata without materializing any field from the archive."""

    def find_class(self, module, name):
        if module == "torch._utils" and name == "_rebuild_tensor_v2":
            return lambda storage, offset, size, stride, *_: (storage, offset, size, stride)
        if module == "torch" and name in ("FloatStorage", "HalfStorage"):
            return {"FloatStorage": torch.float32, "HalfStorage": torch.float16}[name]
        if module == "collections" and name == "OrderedDict":
            return OrderedDict
        raise pickle.UnpicklingError(f"unexpected cache record constructor {module}.{name}")

    def persistent_load(self, record):
        tag, kind, key, _, count = record
        if tag != "storage":
            raise pickle.UnpicklingError(f"invalid tensor storage {tag}")
        return kind, key, count


def existing(path, sha):
    assert path.is_file() and digest(path) == sha, path
    with ZipFile(path) as archive:
        metadata_path, = (p for p in archive.namelist() if p.endswith("/data.pkl"))
        details = TensorIndex(io.BytesIO(archive.read(metadata_path))).load()
        (dtype, key, count), offset, size, stride = details["x"]
        assert dtype == torch.float32 and size[1:] == (2, 20, 32, 64)
        parent = metadata_path.rsplit("/", 1)[0]
        with archive.open(f"{parent}/data/{key}") as stream:
            memory = bytearray(count * 4)
            assert stream.readinto(memory) == len(memory) and not stream.read(1)
        observed = torch.frombuffer(memory, dtype=dtype).as_strided(size, stride, offset)
        return dict(x=observed, **{k: details[k] for k in ("rows","meta") if k in details})


def pick(packet, part, role):
    if role is not None:
        selected = subsets(packet, role)
        return selected, [packet["meta"][j] for j in selected]
    split = "fit" if part.endswith("fit") else "development"
    selected = [i for i, r in enumerate(packet["rows"]) if r["phase"] == split]
    return selected, [packet["rows"][i] for i in selected]


@torch.inference_mode()
def build(part, families, cache=CACHE):
    upstream = list(registrations(part))
    identity = dict(part=part, files=relevant_sources(), cuts=CUTS, families=FAMILIES,
                    prior=[(p.name, sha, source, role) for p, sha, source, role in upstream])
    key = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()[:18]
    cache.mkdir(exist_ok=True, parents=True)
    target = cache / f"{part}_{key}.pt"
    receipt = target.with_suffix(".json")
    if target.is_file() and receipt.is_file():
        info = json.loads(receipt.read_text())
        assert digest(target) == info["sha256"]
        payload = torch.load(target, map_location="cpu", weights_only=False)
        return {k: payload[k].cuda() for k in ("x", "forecast")}, pd.DataFrame(payload["rows"]), info

    rows, observed, predictions = [], [], []
    for path, sha, _, role in upstream:
        source = existing(path, sha)
        selected, meta = pick(source, part, role)
        rows.extend(meta)
        # The saved tensor has entire X for each row. No physical future target is accessed.
        for start in range(0, len(selected), 32):
            ix = selected[start:start + 32]
            x = source["x"][ix].float().contiguous()
            observed.append(x)
            obs = x.cuda()
            forecasts = torch.stack([families.issue(obs[:, :, :cut]) for cut in CUTS], dim=1)
            assert forecasts.shape == (len(x), 3, 4, 2, LEADS, 32, 64) and forecasts.isfinite().all()
            predictions.append(forecasts.cpu())
        print(part, path.name, len(selected), "observed windows prepared", flush=True)
    bank = dict(rows=rows, x=torch.cat(observed), forecast=torch.cat(predictions))
    temp = target.with_suffix(f".{os.getpid()}.part")
    torch.save(bank, temp)
    temp.replace(target)
    info = dict(identity=identity, cache=target.name, sha256=digest(target), windows=len(rows),
                observed_target_ranges=[[cut, cut+LEADS] for cut in CUTS], reads_original_future=False,
                native_calls=0, independent_confirmation_opened=0)
    receipt.write_text(json.dumps(info, indent=2) + "\n")
    return {k: bank[k].cuda() for k in ("x", "forecast")}, pd.DataFrame(rows), info


def make_audit(families, x):
    with torch.inference_mode():
        assert x.shape[2] == 20 and tuple(CUTS) == (8, 12, 16)
        before = x[:, :, :16].contiguous()
        altered = x.clone()
        altered[:, :, 16:] += 2
        assert torch.equal(before, altered[:, :, :16])
        evidence = {}
        for cut in CUTS:
            changed = x.clone()
            changed[:, :, cut:] = changed[:, :, cut:].flip(2) + 2
            p = families.issue(x[:, :, :cut])
            q = families.issue(changed[:, :, :cut])
            drift = float((p-q).abs().max())
            assert drift == 0, (cut, drift)
            evidence[str(cut)] = drift
        return dict(windows=len(x), changed_suffix_max_prediction_drift=evidence)
