"""Compare signed observed innovations and matched residual state controls."""
import argparse
from dataclasses import dataclass

import pandas as pd
import torch

from acquire_poitiers import sha_file, write
from data_band import MatchedWindows
from fit_episode import FITS, strategy
from fit_hidden import signed_rows
from fit_horizon_state import save_receipt
from fit_measured_scope import with_columns
from fit_medium_transfer import records
from fit_response_reliability import ROOT, STEPS, assemble, predict, restore, train
from hidden_cache import HiddenArchive, RECORD, tensor_keys
from medium_matching import matched_ids
from response_reliability import ResponseInputs, evidence, local_response
from ridge_data import FOLDS
from run_innovations import read_json
from score_external import GZIP
from train_prefix import configure

MODES = {
    "innovation_signed": "innovation_signed",
    "innovation_rotated": "innovation_rotated",
    "innovation_raw": "innovation_raw",
    "innovation_parallel": "response_parallel",
}


def rotate(x):
    return torch.stack((-x[:, 1], x[:, 0]), dim=1)


def pack_pair(a, b):
    return torch.stack((a, b), dim=3).flatten(2, 3)


@dataclass
class InnovationInputs:
    inputs: ResponseInputs
    early: torch.Tensor
    change: torch.Tensor
    predicted_change: torch.Tensor
    grades: torch.Tensor

    @property
    def anchor(self):
        return self.inputs.anchor

    def __len__(self):
        return len(self.inputs)

    @classmethod
    def build(cls, inputs):
        early, late = inputs.error.unbind(dim=-1)
        change = late-early
        detached, predicted, base = local_response(pack_pair(early, change))
        grades = evidence(detached, predicted, base, "response_signed")
        return cls(inputs, early, change, predicted, grades)

    def view(self, indices, mode):
        x = self.inputs
        current = torch.cat((x.current[indices], x.explicit[indices]), dim=1)
        compatible = self.predicted_change[indices]
        surprise = self.change[indices] - compatible
        if mode == "innovation_raw":
            compatible, surprise = self.early[indices], self.change[indices]
        elif mode == "innovation_rotated":
            compatible, surprise = rotate(compatible), rotate(surprise)
        extra = pack_pair(compatible, surprise).asinh()
        observed = torch.cat((x.support[indices, :10], extra), dim=1)
        return current, observed, x.error[indices], self.grades[indices]

    def verify(self, indices):
        one = self.view(indices, "innovation_signed")[1][:, -2:].sinh()
        two = self.view(indices, "innovation_rotated")[1][:, -2:].sinh()
        torch.testing.assert_close(one.norm(dim=1), two.norm(dim=1))
        a, b = one.unflatten(2, (3,2)).unbind(3)
        c, d = two.unflatten(2, (3,2)).unbind(3)
        torch.testing.assert_close((a*b).sum(1), (c*d).sum(1), atol=4e-8, rtol=2e-5)
        torch.testing.assert_close(a+b, self.change[indices], atol=3e-6, rtol=1e-5)
        assert (one-two).abs().max() > .1


def late_skill(p, response, fold):
    y, d = response.change, response.predicted_change
    mse = torch.stack((y.square().mean((1,3,4)), (y-d).square().mean((1,3,4))), dim=-1)
    names = p.data["rows"][["file","group","boundary","rate"]].to_dict("records")
    return [dict(**m, scope=p.scope, fold=fold, cut=k, persistence=v[0], mapped=v[1])
            for m, win in zip(names, mse.tolist()) for k,v in zip((4,6,8), win)]


def run(smoke):
    role, seed = "measured", 42
    bank, archive = MatchedWindows(), HiddenArchive()
    out = ROOT / "innovation" / f"{role}_{seed}"
    upstream = FITS / f"{role}_prefix_{seed}_480"
    ident = dict(code={k: sha_file(ROOT / k) for k in ("fit_relative_innovation.py","fit_response_reliability.py",
                                                       "response_reliability.py","INNOVATION.md")},
                 source=bank.provenance, native=sha_file(RECORD/"receipt.json"),
                 anchor=sha_file(upstream/"receipt.json"), arms=list(MODES), seed=seed)
    note = out / "definition.json"
    if not smoke:
        out.mkdir(exist_ok=True, parents=True)
        if not note.exists():
            write(note, ident)
        assert read_json(note) == ident
    metrics, utility, check, receipts = [], [], [], {}
    for fold in range(len(FOLDS)):
        a, _, panels, recent, _, cutoff, *_ = bank.fold(fold)
        train_ids = matched_ids(recent, len(a.data["rows"]))["measured"]
        point, proxy = strategy(role, fold, seed, cutoff)
        data = InnovationInputs.build(assemble(a, train_ids, archive, point, proxy))
        target = a.data["y"][train_ids]
        order = read_json(upstream / str(fold) / "direct_moment" / "order.json")
        if smoke:
            data.verify(order[0])
            for mode in MODES.values():
                train(out, data, target, order[:4], [], mode, seed, None, True)
            print("Aligned innovation, invariance of rotated controls, exact initialization and live gradients.", flush=True)
            return
        seen = set(tensor_keys(a.data["x"][train_ids]))
        held = []
        for p in panels:
            assert seen.isdisjoint(tensor_keys(p.data["x"]))
            x = InnovationInputs.build(assemble(p, slice(None), archive, point, proxy))
            held.append((p,x))
            check.extend(late_skill(p,x,fold))
            records(metrics,p,fold,"response_anchor",0,seed,x.anchor.cpu())
        for arm, pass_mode in MODES.items():
            folder = out / str(fold) / arm
            train(folder, data, target, order, held, pass_mode, seed, sha_file(note), False)
            receipts[f"{fold}/{arm}"] = sha_file(folder / "receipt.json")
            for step in STEPS:
                head = restore(folder, step)
                for p,x in held:
                    d = predict(head, x, pass_mode)[0]
                    value = x.anchor.cpu() + d
                    records(metrics,p,fold,arm,step,seed,value)
                    signed_rows(utility,p,arm,role,fold,seed,step,value,d)
            print("Relative innovation readout with true physical supervision", fold, arm, flush=True)
    scores = with_columns(pd.DataFrame(metrics))
    key = ["scope","file","boundary","rate","arm","checkpoint","seed"]
    assert not scores.duplicated(key+["lead"]).any() and scores.groupby(key).lead.nunique().eq(20).all()
    scores.to_csv(out / "physical_leads.csv.gz", index=False, compression=GZIP)
    pd.DataFrame(utility).to_csv(out / "signed_utility.csv.gz", index=False, compression=GZIP)
    pd.DataFrame(check).to_csv(out / "observed_innovation.csv", index=False)
    save_receipt(out, "receipt.json", definition=sha_file(note), fits=receipts, updates=len(receipts)*STEPS[-1],
                 new_native_denoises=0, new_confirmation_opened=0)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true")
    a = parser.parse_args()
    configure()
    torch.backends.cuda.matmul.allow_tf32 = False
    run(a.smoke)
