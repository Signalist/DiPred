"""Choose on development only and bind every official evaluation identity."""

from pathlib import Path

import torch

from research.corrector.run import sha
from research.corrector_residual_optimization.fit import track_weights
from research.corrector_spacetime_validation.fit import atomic_json
from research.corrector_transfer_diagnosis.candidates import catalog
from research.corrector_transfer_diagnosis.development import keyed_table
from research.corrector_window_study.data import read_json

from .matrix import CHECKPOINTS, PRESSURE, grid, pressure_grid
from .model import correction
from .protocol import ANCHORED, OUT, ROOT
from .weights import load_archived


@torch.inference_mode()
def dev_ranking(records, original, original_inputs, expanded, expanded_inputs, scale):
    scopes = [(label, data, features, list(range(len(data.cases))))
              for label, data, features in (("original", original, original_inputs), ("extended", expanded, expanded_inputs))]
    scopes.extend((block, expanded, expanded_inputs, [i for i, r in enumerate(expanded.cases) if r["block"] == block])
                  for block in ("early", "middle", "late"))
    by_data = {}
    for label, data, features, indices in scopes:
        blocks = by_data.setdefault(id(data), dict(data=data, features=features, blocks={}))["blocks"]
        local = type("CaseList", (), {"cases": [data.cases[i] for i in indices], "p": data.p})()
        blocks[label] = indices, track_weights(local)
    rows = []
    for name, record in records.items():
        spec = record["specification"]
        branch = spec["branch"]
        complexity = (int(branch != "CR0")+int(branch == "CR-RP"), len(spec["interior"])+len(spec["boundary"]))
        for checkpoint in record["training"]:
            step = checkpoint["step"]
            if not step:
                continue
            net = load_archived(checkpoint, expanded.p.device)
            for suite in by_data.values():
                data = suite["data"]
                inference = suite["features"][branch]
                mse = []
                for j, x in enumerate(inference.split(8)):
                    begin = 8*j
                    target = data.y[begin:begin+len(x)].double()-data.p[begin:begin+len(x)].double()
                    estimate = correction(net, x, scale).double()
                    mse.append((estimate-target).square().mean((1, 2, 3, 4)))
                window = torch.cat(mse)
                for label, (ids, weights) in suite["blocks"].items():
                    actual = float((window[ids]*weights).sum())
                    rows.append(dict(arm=name, scope=label, step=step, mse=actual, history_slots=complexity[0],
                                     active_terms=complexity[1], checkpoint_sha256=checkpoint["sha256"]))
        print("DEVELOPMENT RANKED", name, flush=True)
    return rows


def pick(rows, scope, fixed, arm=None):
    legal = [r for r in rows if r["scope"] == scope and (not fixed or r["step"] == 6000)
             and (arm is None or r["arm"] == arm)]
    return min(legal, key=lambda r: (r["mse"], r["history_slots"], r["active_terms"], r["step"], r["arm"]))


def signed_records(groups):
    signed, ledger = {}, []
    for scope, (cells, recovery) in groups.items():
        assert set(cells) == set(grid() if scope == "main" else pressure_grid())
        for name, record in {**cells, **{f"prefix_{name}": value for name, value in recovery.items()}}.items():
            rows = record["training"]
            steps = [r["step"] for r in rows]
            terminal = 1000 if name.startswith("prefix_") else 6000
            assert steps == [s for s in CHECKPOINTS if s <= terminal]
            for row in rows:
                assert sha(ROOT / row["path"]) == row["sha256"]
                signed[row["path"]] = row["sha256"]
                ledger.append(dict(row, cohort=scope, arm=name, reused=record["reused"]))
            for state in record.get("states", []):
                assert sha(ROOT / state["path"]) == state["sha256"]
                signed[state["path"]] = state["sha256"]
            prefix = record.get("config", {}).get("shared")
            if prefix:
                assert sha(ROOT / prefix["path"]) == prefix["sha256"]
                signed[prefix["path"]] = prefix["sha256"]
    return signed, ledger


def select_and_freeze(study, main, outer, development, archives):
    models, _ = main
    originals, old_input, expanded, expanded_input = development
    rank = dev_ranking(models, originals, old_input, expanded, expanded_input, study.scale)
    keyed_table(OUT / "development_ranking.csv", rank)
    choices = dict(extended=pick(rank, "extended", True), early_checkpoint=pick(rank, "extended", False),
                   original=pick(rank, "original", True),
                   time_blocks={key: pick(rank, key, True) for key in ("early", "middle", "late")},
                   model_checkpoint={name: pick(rank, "extended", False, name)["step"] for name in models})
    atomic_json(OUT / "selections.json", choices)
    # No optional model was preregistered. Keep the complete mandatory matrix as the formal study.
    rows = [r for r in rank if r["step"] == 6000 and r["scope"] == "extended"]
    fixed = {r["arm"]: r["mse"] for r in rows}
    support = {b: fixed[f"{b}-F1111"] - fixed[f"{b}-J4-cross-add"] for b in ("CR-R", "CR-RP")}
    (OUT / "exploration_log.md").write_text(
        "# 自主探索记录\n\n"
        f"扩展开发物理 MSE 的 J4-in 减 cross-add 为 {support}。\n\n"
        "正式矩阵保留原始时空约束、跨窗边界试验和历史输入对照。"
        "本轮未新增显式传导、错配训练、结构匹配或训练时间覆盖配置。"
        "历史干预属于预登记的推理诊断。真实一阶与首个二阶边界匹配抵消相同历史锚点，等价于首帧误差重加权。\n",
        encoding="utf-8")
    refs, certificate = catalog(read_json(ANCHORED / "FROZEN.json"))
    comparators = {b: archives[b][()] for b in ("CR-E", "CR-RE")}
    groups = {"main": main, **outer}
    signed, ledger = signed_records(groups)
    for record in comparators.values():
        signed.update({r["path"]: r["sha256"] for r in record["training"]})
    keyed_table(OUT / "training.csv", ledger)
    costs = []
    for scope, (cells, recovery) in groups.items():
        for name, record in (*cells.items(), *((f"prefix_{name}", r) for name, r in recovery.items())):
            origin = record.get("config", record.get("origin_config"))
            terminal = record["training"][-1]["step"]
            starting_step = origin.get("first", 0)
            costs.append(dict(cohort=scope, arm=name, reused=record["reused"], starting_step=starting_step,
                              terminal_step=terminal, archived_elapsed_seconds=record["elapsed_seconds"],
                              current_optimizer_updates=0 if record["reused"] else terminal-starting_step,
                              current_elapsed_seconds=0. if record["reused"] else record["elapsed_seconds"]))
    keyed_table(OUT / "training_cost.csv", costs)
    account = dict(new_main=sum(not r["reused"] for r in models.values()),
                   reused_main=sum(r["reused"] for r in models.values()),
                   new_pressure=sum(not r["reused"] for cells, _ in outer.values() for r in cells.values()),
                   reused_pressure=sum(r["reused"] for cells, _ in outer.values() for r in cells.values()),
                   prefixes=sum(len(recovery) for _, recovery in groups.values()), optional=0, new_teachers=0, technical_recovery=1)
    assert account["new_main"]+account["reused_main"] == 51
    assert account["new_pressure"]+account["reused_pressure"] == 18 and set(outer) == set(PRESSURE)
    assert sum(v for k, v in account.items() if not k.startswith("reused")) <= 80
    reused = {scope: {name: r["source_manifest"] for name, r in cells.items() if r["reused"]}
              for scope, (cells, _) in groups.items()}
    atomic_json(OUT / "reuse_audit.json", dict(reused=reused, comparator_sources=comparators, counts=account))
    file_names = [p for p in OUT.glob("*.json") if p.name != "FROZEN.json"]
    file_names += [OUT / name for name in ("PROTOCOL.md", "exploration_log.md", "execution_log.md", "weight_candidates.csv",
                                            "gradient_diagnostics.csv", "boundary_statistics.csv", "development_ranking.csv", "training.csv", "training_cost.csv")]
    source = {str(path.relative_to(ROOT)): sha(path) for path in sorted(Path(__file__).parent.glob("*.py"))}
    freeze = dict(bindings={p.name: sha(p) for p in file_names}, source=source, checkpoints=signed,
                  selections=choices, training_count=account, references=refs, reference_certificate=certificate,
                  prior_test_manifest_blob=study.prior["prior_test_manifest_blob"])
    atomic_json(OUT / "FROZEN.json", freeze)
    print("FROZEN", sha(OUT / "FROZEN.json"), choices["extended"], account, flush=True)
    return read_json(OUT / "FROZEN.json")
