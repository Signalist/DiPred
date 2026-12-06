"""Make measured, held-in-window directional utility available to the corrector."""
import argparse
import json
from pathlib import Path

import torch

from episode_data import HERE, file_hash, ANCHOR
from local_response import DirectionAdapter, response_matrix, bound_response
from run_adaptation import setup_fit
import score_adaptation
import replay_adaptation

ARMS = ("check_signed", "check_magnitude", "check_displaced")
FITTING = 16


def held_checks(gram, cross):
    early_gram = gram[:, :FITTING].mean(1)
    early_cross = cross[:, :FITTING].mean(1)
    test_gram = gram[:, FITTING:].mean(1)
    test_cross = cross[:, FITTING:].mean(1)
    output = []
    for mode in ("matrix", "scalar"):
        estimate = bound_response(response_matrix(early_gram, early_cross, mode))
        alignment = (estimate * test_cross).sum((-2, -1))
        energy = ((estimate @ test_gram) * estimate).sum((-2, -1))
        output.extend(((2 * alignment - energy).asinh(), alignment.asinh()))
    return torch.stack(output, -1)


class ValidatedResponse(DirectionAdapter):
    def __init__(self, inputs, arm):
        if arm not in ARMS:
            raise ValueError(arm)
        super().__init__(inputs + 4, "adapt_matrix")
        self.check_mode = arm

    def forward(self, base, odd, direction, scale, key, gram, cross, sign=None, details=False,
                state_mode="learned", return_state=False):
        v = held_checks(gram, cross)
        if self.check_mode == "check_magnitude":
            v = v.abs()
        if self.check_mode == "check_displaced":
            v = v.roll(shifts=(1, 2), dims=(1, 2))
        repeated = v[:, None].expand(-1, base.shape[1], -1, -1, -1)
        return super().forward(torch.cat((base, repeated), -1), odd, direction, scale, key[:, :FITTING],
                               gram[:, :FITTING], cross[:, :FITTING], sign=sign, details=details,
                               state_mode=state_mode, return_state=return_state)


def run(out, action, seeds, steps):
    if action == "fit":
        trainer = setup_fit()
        trainer.Innovation = ValidatedResponse
        for seed in seeds:
            trainer.run(out, ARMS, seed, steps)
            for arm in ARMS:
                p = out / f"{arm}_{seed}_{steps}_identity.json"
                data = json.loads(p.read_text())
                data.update(validation_response_code=file_hash(Path(__file__).resolve()), center=file_hash(ANCHOR),
                            first_episodes=[8, 12], held_observed_origin=16,
                            episodes={r: file_hash(HERE / f"{r}_identity.json") for r in trainer.FIT + trainer.VALID})
                p.write_text(json.dumps(data, indent=2) + chr(10))
    else:
        score_adaptation.DirectionAdapter = ValidatedResponse
        if action == "score":
            score_adaptation.run(out, seeds, steps, ARMS)
        else:
            replay_adaptation.run(out, seeds, steps, ARMS)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("fit", "score", "replay"))
    p.add_argument("--seeds", nargs="+", type=int, default=[42])
    p.add_argument("--steps", type=int, default=1800)
    p.add_argument("--out", type=Path, default=HERE / "checked")
    a = p.parse_args()
    run(a.out, a.action, a.seeds, a.steps)
