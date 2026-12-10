"""Run the established source fit, score and development replay with a causal state."""
import argparse
import importlib.util
import json
from pathlib import Path

from causal_state import HERE, SIGNED, ARMS, ResidualState, state_inputs
from direction_data import file_hash


def load_program(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def scoring_program():
    score = load_program("signed_score_for_causal_state", SIGNED / "score_alignment.py")
    score.Innovation = ResidualState
    score.model_inputs = state_inputs
    return score


def run(action, out, seeds, steps, arms):
    if action == "fit":
        train = load_program("signed_fit_for_causal_state", SIGNED / "fit_signed.py")
        train.Innovation = ResidualState
        train.model_inputs = state_inputs
        for seed in seeds:
            train.run(out, arms, seed, steps)
            for arm in arms:
                p = out / f"{arm}_{seed}_{steps}_identity.json"
                r = json.loads(p.read_text())
                r.update(resolved_model_code=file_hash(HERE / "causal_state.py"),
                         runner_code=file_hash(Path(__file__)), objective="20-frame physical point MSE")
                p.write_text(json.dumps(r, indent=2) + "\n")
        return
    score = scoring_program()
    if action == "score":
        score.run(out, seeds, steps, arms)
        (out / "state_runner.json").write_text(json.dumps(dict(
            state=file_hash(HERE / "causal_state.py"), runner=file_hash(Path(__file__)),
            scorer=file_hash(SIGNED / "score_alignment.py"), source_receipt=file_hash(out / "score_receipt.json")),
            indent=2) + "\n")
    else:
        replay = load_program("signed_replay_for_causal_state", SIGNED / "replay_signed.py")
        replay.models = score.models
        replay.model_inputs = state_inputs
        replay.run(out, seeds, steps, arms)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("fit", "score", "replay"))
    p.add_argument("--steps", type=int, default=1800)
    p.add_argument("--seeds", nargs="+", type=int, default=[42])
    p.add_argument("--arms", nargs="+", choices=ARMS, default=ARMS)
    p.add_argument("--out", type=Path, default=HERE / "screen")
    a = p.parse_args()
    run(a.action, a.out, a.seeds, a.steps, a.arms)
