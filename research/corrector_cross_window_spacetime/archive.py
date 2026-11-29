"""Admit existing checkpoints only when their exact model and training identity match."""

from collections import defaultdict

import torch

from research.corrector.run import sha
from research.corrector_residual_feedback.data import guard
from research.corrector_residual_feedback.fit import state_digest
from research.corrector_spacetime_optimization.fit import config_hash
from research.corrector_window_study.data import read_json, tensor_sha

from .loss import TERMS
from .matrix import CHECKPOINTS
from .model import BRANCHES
from .protocol import FEEDBACK, LEGACY, ROOT, VALIDATION


def located(root, record):
    rows = [dict(row, path=str((root / row["checkpoint"]).relative_to(ROOT))) for row in record["training"]]
    assert [row["step"] for row in rows] == list(CHECKPOINTS)
    assert all(sha(ROOT / row["path"]) == row["sha256"] for row in rows)
    return dict(training=rows, origin_config=record["config"], elapsed_seconds=record["elapsed_seconds"], reused=True)


def verify_prefix(path, start, checkpoint, plan_hash, origin_config_hash=None):
    state = torch.load(path, map_location="cpu", weights_only=False)
    assert state["step"] == state["scheduler"]["last_epoch"] == start == checkpoint["step"]
    assert {int(v["step"]) for v in state["optimizer"]["state"].values()} == {start}
    assert set(state["rng"]) == {"python", "numpy", "torch", "cuda"}
    assert state.get("schedule_sha256", state.get("schedule")) == plan_hash
    if origin_config_hash is not None:
        assert state["config_hash"] == origin_config_hash
    assert state_digest(state["model"]) == state_digest(torch.load(ROOT / checkpoint["path"], map_location="cpu", weights_only=True))
    return dict(path=str(path.relative_to(ROOT)), sha256=sha(path), step=start)


def historical_library(study, train, original_design, training_design):
    frozen = guard(LEGACY)
    audit = read_json(LEGACY / "artifact_audit.json")
    assert audit["passed"] and audit["freeze_sha256"] == sha(LEGACY / "FROZEN.json")
    positions = {branch: (tensor_sha(training_design[branch]), tensor_sha(original_design[branch]))
                 for branch in ("CR-R", "CR-RP")}
    library = defaultdict(dict)
    prefixes = {}
    for branch, (train_hash, dev_hash) in positions.items():
        old = BRANCHES[branch]
        previous = study.old_runs[old]["config"]
        assert previous["train_input"] == train_hash and previous["dev_input"] == dev_hash
        plan = tensor_sha(study.schedule)
        for name, registered in sorted(frozen["selections"]["models"].items()):
            if not name.startswith(old + "_"):
                continue
            record = read_json(LEGACY / f"run_{name}.json")
            cfg = record["config"]
            if set(cfg["weights"]) - set(TERMS):
                continue
            assert all(record[key] == value for key, value in registered.items())
            assert record["config_hash"] == config_hash(cfg)
            assert (cfg["branch"], cfg["seed"], cfg["updates"], cfg["scale"]) == (old, 42, 6000, study.scale)
            assert cfg["schedule_sha256"] == plan and cfg["lr"] == .001 and cfg["weight_decay"] == 1e-5
            assert (cfg["previous_train_input"], cfg["previous_dev_input"]) == (train_hash, dev_hash)
            path = LEGACY / f"shared_{old}.pt"
            if cfg["weights"]:
                assert cfg["first"] == 1000 and cfg["shared_sha256"] == sha(path)
            else:
                assert cfg["first"] == 0
            item = dict(located(LEGACY, record), source=name, source_manifest=str((LEGACY / f"run_{name}.json").relative_to(ROOT)))
            assert all(frozen["checkpoints"][row["checkpoint"]] == row["sha256"] for row in item["training"])
            library[branch].setdefault(tuple(sorted(cfg["weights"].items())), item)
            if not cfg["weights"]:
                prefixes[branch] = verify_prefix(path, 1000, item["training"][6], plan, record["config_hash"])
    plain = read_json(FEEDBACK / "fit_A.json")
    config = plain["config"]
    assert config["train_P"] == tensor_sha(train.p) and config["train_Y"] == tensor_sha(train.y)
    assert config["schedule_sha256"] == tensor_sha(study.schedule) and config["scale"] == study.scale
    assert config["train_input"] == tensor_sha(training_design["CR0"])
    assert config["dev_input"] == tensor_sha(original_design["CR0"])
    assert config["seed"] == 42 and config["updates"] == 6000 and config["channels"] == 12
    assert config["lr"] == .001 and config["weight_decay"] == 1e-5
    library["CR0"][()] = dict(located(FEEDBACK, plain), source="A", source_manifest=str((FEEDBACK / "fit_A.json").relative_to(ROOT)))
    for branch in ("CR-E", "CR-RE"):
        old = BRANCHES[branch]
        path = FEEDBACK / f"fit_{old}.json"
        record = read_json(path)
        cfg = record["config"]
        assert cfg["seed"] == 42 and cfg["updates"] == 6000 and cfg["channels"] == 12 and cfg["scale"] == study.scale
        assert cfg["train_P"] == config["train_P"] and cfg["train_Y"] == config["train_Y"]
        assert all(cfg[k] == config[k] for k in ("schedule_sha256", "initialization", "lr", "weight_decay"))
        assert cfg["train_input"] == tensor_sha(training_design[branch])
        assert cfg["dev_input"] == tensor_sha(original_design[branch])
        library[branch][()] = dict(located(FEEDBACK, record), source=old, source_manifest=str(path.relative_to(ROOT)))
    return library, prefixes


def pressure_library(scope, active, design, schedule):
    audit = read_json(VALIDATION / "artifact_audit.json")
    assert audit["passed"] and audit["freeze_sha256"] == sha(VALIDATION / "FROZEN.json")
    archive, prefixes = defaultdict(dict), {}
    plan = tensor_sha(schedule)
    for branch in ("CR-R", "CR-RP"):
        old = BRANCHES[branch]
        name = f"outer_{scope}_{old}_MSE"
        path = VALIDATION / "fits" / f"{name}.json"
        record = read_json(path)
        cfg = record["config"]
        assert cfg["branch"] == old and not cfg["weights"] and cfg["layout"] == "NCDHW" and cfg["first"] == 0
        assert cfg["scale"] == active.scale and cfg["schedule"] == plan and cfg["seed"] == 42
        assert (cfg["updates"], cfg["lr"], cfg["lr_end"], cfg["weight_decay"], cfg["clip"], cfg["batch"]) == (6000, .001, 1e-6, 1e-5, 1, 8)
        assert cfg["inputs"] == dict(train=tensor_sha(design[branch]), target=tensor_sha((active.data.y-active.data.p)/active.scale),
                                     development=None)
        assert cfg["origin"]["files"] == sorted({r["file"] for r in active.data.cases})
        assert record["config_hash"] == config_hash(cfg)
        item = dict(located(VALIDATION, record), source=name, source_manifest=str(path.relative_to(ROOT)))
        assert all(audit["checkpoints"][row["path"]] == row["sha256"] for row in item["training"])
        archive[branch][()] = item
        prefixes[branch] = verify_prefix(VALIDATION / f"shared_outer_{scope}_{old}.pt", 1000, item["training"][6], plan,
                                         record["config_hash"])
    return archive, prefixes
