"""Test whether later physical prediction errors train a more useful legal initial state."""

import pandas as pd
import torch
from torch import nn

from acquire_poitiers import sha_file, write
from fit_horizon_state import OUT as HORIZON, ROOT, add_rows, fixed_forecast, open_cache, save_receipt
from fit_measured_scope import STEPS, with_columns
from fit_signed_state import inputs
from frame_reference import rate_id
from initial_inputs import KEYS, fields, fold, observed, sources
from initial_seed import SeedReadout, features as first_features
from innovation_state import InnovationState, features as context_features
from local_context_operator import SCALE
from physical_scores import fit_scores
from replicate_middle_direct import draws
from run_innovations import read_json
from score_components import checked
from score_external import GZIP
from score_horizon import interval_raw, reference_table

OUT = ROOT / "training_credit"
MODES = ("learn_all_frame_credit", "cut_tail_credit")
SEED = 42


class CreditState(nn.Module):
    def __init__(self):
        super().__init__()
        self.initial = SeedReadout()
        self.tail = InnovationState()

    def forward(self, initializer, cues, mode, lock=False):
        shift, _ = self.initial(*initializer, "seed_signed")
        z = cues[2] + shift
        state = z.detach() if mode == "cut_tail_credit" else z
        tail, context, _ = self.tail(*cues[:2], state, *cues[3:], mode="parallel_signed")
        first = torch.zeros_like(shift) if lock else shift
        return torch.cat((first.unsqueeze(2), tail[:, :, 1:]), dim=2), shift, context


def pack(part, bank, point, seed, key):
    x = observed(part, bank)
    return first_features(part, x, point, key), context_features(part, x, seed, point, rate_id(part, point), key)


def train(out, packed, base, y, order, mode, definition):
    if (out / "receipt.json").exists():
        note = read_json(out / "receipt.json")
        assert note["definition"] == definition and read_json(out / "order.json") == order
        assert all(sha_file(out / p) == v for p, v in note["products"].items())
        return
    torch.manual_seed(SEED)
    net = CreditState().cuda()
    rest = [p for name, p in net.named_parameters() if name != "tail.lead_weights"]
    opt = torch.optim.AdamW([dict(params=rest), dict(params=[net.tail.lead_weights], lr=.008)],
                            lr=.00055, weight_decay=.001)
    updates = []
    for j, ids in enumerate(order, 1):
        change, state, context = net(*(tuple(t[ids] for t in p) for p in packed), mode)
        point = base[ids] + change
        mse = ((point-y[ids])/SCALE).square()
        if j == 1:
            assert torch.equal(point, base[ids])
        opt.zero_grad(set_to_none=True)
        tail_grad = None
        if j in (2, 160, 480):
            arg = net.initial.out[-1].weight
            grad = torch.autograd.grad(mse[:, :, 1:].mean(), arg, allow_unused=True, retain_graph=True)[0]
            tail_grad = 0.0 if grad is None else grad.norm().item()
            assert (tail_grad > 0) == (mode == "learn_all_frame_credit")
        mse.mean().backward()
        norm = nn.utils.clip_grad_norm_(net.parameters(), .8)
        first_grad = net.initial.first[0].weight.grad.norm()
        if j == 2:
            assert first_grad > 0
        opt.step()
        d = (mse.mean(), mse[:, :, 0].mean(), mse[:, :, :5].mean(), mse[:, :, -5:].mean(),
             change.square().mean(), state.var(), context.var(), norm, first_grad)
        updates.append([j, *torch.stack(d).detach().cpu().tolist(), tail_grad])
        if j in STEPS:
            torch.save(net.state_dict(), out / f"step{j}.pt")
    names = ["step", "mse", "first", "early5", "late5", "energy", "state_variance", "context_variance",
             "grad", "initial_grad", "isolated_tail_to_initializer_gradient"]
    pd.DataFrame(updates, columns=names).to_csv(out / "train.csv", index=False)
    write(out / "order.json", order)
    save_receipt(out, "receipt.json", definition=definition, mode=mode, updates=len(order),
                 parameters=sum(v.numel() for v in net.parameters()))


@torch.inference_mode()
def run_prediction(out, step, packed, mode, locked):
    path = out / f"step{step}.pt"
    assert sha_file(path) == read_json(out / "receipt.json")["products"][path.name]
    net = CreditState().cuda().eval()
    net.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    chunks = (tuple(zip(*(t.split(8) for t in p))) for p in packed)
    return torch.cat([net(fs, ctx, mode, lock=locked)[0].cpu() for fs, ctx in zip(*chunks)])


def run():
    panels, groups, middle, provenance = sources()
    bank = fields((*panels.values(), middle))
    cache = open_cache()
    path = OUT / "definition.json"
    freeze = dict(code=sha_file(__file__), protocol=sha_file(OUT / "PROTOCOL.md"),
                  model=sha_file(ROOT / "innovation_state.py"), inputs=provenance, seed=SEED, arms=list(MODES),
                  nested=sha_file(ROOT.parent / "measured_initial_state/nested_seed/receipt.json"))
    if not path.exists():
        write(path, freeze)
    assert read_json(path) == freeze
    rows, fits = [], {}
    for f, held in enumerate(groups):
        a, b, source, panel, legal, ids, scope = fold(panels, held, middle, f)
        issue = cache["folds"][f]
        assert issue["train_rows"] == source["rows"][KEYS].to_dict("records")
        assert issue["outer_rows"] == legal["rows"][KEYS].to_dict("records") and issue["scope"] == scope
        d, v, z, u = (issue[k].cuda() for k in ("primary_train", "primary_outer", "seed_train", "seed_outer"))
        x, q = (pack(source, bank, d, z, 7720+f), pack(legal, bank, v, u, 25930+f))
        base, held_base = fixed_forecast(d, z), fixed_forecast(v, u).cpu()
        target = inputs(panel, ids)
        order = draws(a, b, f, SEED)
        for mode in MODES:
            key = f"{f}/{mode}"
            directory = OUT / key
            directory.mkdir(exist_ok=True, parents=True)
            train(directory, x, base, source["y"], order, mode, sha_file(path))
            fits[key] = sha_file(directory / "receipt.json")
            for step in STEPS:
                predict = run_prediction(directory, step, q, mode, False)
                add_rows(rows, target, [(mode, step, held_base+predict)], scope, SEED, f)
                if step == STEPS[-1]:
                    isolated = torch.cat((held_base[:, :, :1], held_base[:, :, 1:] + predict[:, :, 1:]), dim=2)
                    add_rows(rows, target, [(mode+"_fixed_first_diag", step, isolated)], scope, SEED, f)
            print(f, mode, "evaluated", flush=True)
    frame = with_columns(pd.DataFrame(rows))
    assert frame.groupby(["scope", "file", "boundary", "rate", "arm", "checkpoint"]).lead.nunique().eq(20).all()
    frame.to_csv(OUT / "physical_leads.csv.gz", index=False, compression=GZIP)
    base = checked(HORIZON / "42", "physical_leads.csv.gz")
    raw = pd.concat((frame, base, reference_table()), ignore_index=True)
    pairs = [("learn_all_frame_credit", r) for r in ("cut_tail_credit", "joint_by_rate_lead", "seed_only", "fixed_motion")]
    pairs.append(("learn_all_frame_credit_fixed_first_diag", "cut_tail_credit_fixed_first_diag"))
    fit_scores(raw, pairs, STEPS).to_csv(OUT / "paired.csv", index=False)
    interval_raw(raw, pairs).to_csv(OUT / "interval_paired.csv", index=False)
    save_receipt(OUT, "receipt.json", definition=sha_file(path), fits=fits, updates=len(fits)*STEPS[-1],
                 new_native_denoises=0, new_confirmation_opened=0)


if __name__ == "__main__":
    run()
