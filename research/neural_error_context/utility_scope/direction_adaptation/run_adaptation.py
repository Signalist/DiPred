"""Fit and score local direction adaptation on the existing signed-data and H+ interface."""
import argparse
import importlib.util
import json
from pathlib import Path

import torch

from episode_data import HERE, SIGNED, PACKETS, load_episode, file_hash, ANCHOR
from local_response import ARMS, DIRECTED, DirectionAdapter, adapt_inputs


def program(name, source):
    spec = importlib.util.spec_from_file_location(name, SIGNED / source)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def setup_fit():
    trainer = program("signed_fit_local_adaptation", "fit_signed.py")
    common = trainer.join

    def join(packs, roles):
        a, m = common(packs, roles)
        for k in PACKETS:
            a[k] = torch.cat([packs[r][k] for r in roles]).cuda()
        return a, m

    trainer.Innovation = DirectionAdapter
    trainer.model_inputs = adapt_inputs
    trainer.load = load_episode
    trainer.join = join
    return trainer


def run_fit(out, seeds, steps, arms, holdout=None):
    fit = setup_fit()
    if holdout:
        def fit_source(role):
            pack = load_episode(role)
            n = len(pack["meta"])
            include = torch.tensor([i for i,r in enumerate(pack["meta"]) if r["domain"] != holdout], dtype=torch.long)
            meta = [pack["meta"][i] for i in include.tolist()]
            return {k: (meta if k == "meta" else
                     v[include] if isinstance(v, torch.Tensor) and len(v) == n else v)
                    for k, v in pack.items()}
        fit.load = fit_source
    for seed in seeds:
        fit.run(out, arms, seed, steps)
        for arm in arms:
            p = out / f"{arm}_{seed}_{steps}_identity.json"
            data = json.loads(p.read_text())
            data.update(adaptation_code=file_hash(HERE / "local_response.py"),
                        run_code=file_hash(Path(__file__)), center=file_hash(ANCHOR), excluded_family=holdout,
                        episodes={r: file_hash(HERE / f"{r}_identity.json") for r in fit.FIT + fit.VALID})
            p.write_text(json.dumps(data, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seeds", nargs="+", type=int, default=[42])
    p.add_argument("--steps", type=int, default=1800)
    p.add_argument("--arms", nargs="+", choices=ARMS + DIRECTED, default=ARMS)
    p.add_argument("--holdout", choices=["numerical_cylinder", "numerical_fsi"])
    p.add_argument("--out", type=Path, default=HERE / "screen")
    a = p.parse_args()
    run_fit(a.out, a.seeds, a.steps, a.arms, a.holdout)
