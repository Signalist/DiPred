"""Intervene on the signed model's confidence and report physical sensitivity."""
import argparse
from contextlib import ExitStack

import pandas as pd
import torch

from acquire_poitiers import sha_file
from data_band import MatchedWindows
from fit_episode import strategy
from fit_horizon_state import save_receipt
from fit_measured_scope import with_columns
from fit_medium_transfer import records
from fit_response_reliability import ROOT, STEPS, assemble, predict, restore
from hidden_cache import HiddenArchive
from ridge_data import FOLDS
from score_components import checked
from score_external import GZIP
from train_prefix import configure

PRIMARY = "response_signed"


def intervene(net, inputs, mode, cut=None):
    def zero(_module, _arguments, value):
        return torch.zeros_like(value)

    def constant_query(_module, _arguments, value):
        out = torch.zeros_like(value)
        out[:, 0] = 2.
        return out

    def force_key(_module, _arguments, value):
        key = torch.zeros_like(value[:, :4])
        key[:, 0, cut] = 120.
        return torch.cat((key, value[:, 4:]), dim=1)

    with ExitStack() as hooks:
        hooks.callback(net.quality.register_forward_hook(zero).remove)
        if cut is not None:
            hooks.callback(net.query.register_forward_hook(constant_query).remove)
            hooks.callback(net.content.register_forward_hook(force_key).remove)
        elif mode == "uniform":
            hooks.callback(net.query.register_forward_hook(zero).remove)
        value = predict(net, inputs, PRIMARY)
    if cut is not None:
        assert torch.equal(value[2][:, :, cut], torch.ones_like(value[2][:, :, cut]))
    return value


@torch.inference_mode()
def run(role):
    bank, archive = MatchedWindows(), HiddenArchive()
    path = ROOT / "fits" / f"{role}_42"
    fits = checked(path, "physical_leads.csv.gz")
    old = fits.query("arm == @PRIMARY and checkpoint == 480")
    raw, effect = [], []
    out = ROOT / "attention" / role
    out.mkdir(exist_ok=True, parents=True)
    for fold in range(len(FOLDS)):
        _, _, panels, _, _, cutoff, *_ = bank.fold(fold)
        ref, proxy = strategy(role, fold, 42, cutoff)
        model = restore(path / str(fold) / PRIMARY, STEPS[-1])
        for p in panels:
            x = assemble(p, slice(None), archive, ref, proxy)
            base, truth = x.anchor.cpu(), p.data["y"].cpu()
            full = predict(model, x, PRIMARY)
            alternatives = {
                "attention_signed": full,
                "attention_absolute": predict(model, x, "response_absolute"),
                "attention_rotated": predict(model, x, "response_rotated"),
                "attention_without_grade": intervene(model, x, "without_grade"),
                "attention_uniform": intervene(model, x, "uniform"),
            }
            fixed = ["attention_signed"]
            for index, cut in enumerate((4,6,8)):
                label = f"attention_cut{cut}"
                alternatives[label] = intervene(model, x, "force", index)
                fixed.append(label)
            stack = torch.stack([alternatives[k][0] for k in fixed], dim=1)
            candidates = (base.unsqueeze(1) + stack - truth.unsqueeze(1)).square().mean((2,3,4,5))
            index = candidates.argmin(1)
            fixed_oracle = stack[torch.arange(len(x)), index]
            records(raw, p, fold, "offline_window_cut_oracle", 0, 42, base + fixed_oracle)
            for label, (delta, state, weights, gate) in alternatives.items():
                records(raw, p, fold, label, 0, 42, base + delta)
                values = torch.stack(tuple(x.mean((1,2,3,4)) for x in (
                    delta.square(), (delta-full[0]).square(), (state-full[1]).square(),
                    (weights-full[2]).abs(), (gate-full[3]).abs())), dim=1)
                fields = p.data["rows"][["file","group","boundary","rate"]].to_dict("records")
                effect.extend(dict(**m, scope=p.scope, fold=fold, arm=label, selected_offline=fixed[j],
                                   increment_energy=v[0], prediction_change_energy=v[1], state_change_energy=v[2],
                                   attention_mae=v[3], gate_mae=v[4])
                              for m,v,j in zip(fields,values.tolist(),index.tolist()))
        print("Confidence intervention and isolated fixed-weight contextual ceiling", role, fold, flush=True)
    table = with_columns(pd.DataFrame(raw))
    check = table.query("arm=='attention_signed'")
    key = ["scope","file","rate","boundary","seed","lead"]
    assert not check.duplicated(key).any()
    pd.testing.assert_series_equal(check.set_index(key).mse.sort_index(), old.set_index(key).mse.sort_index(),
                                   rtol=1e-6, atol=1e-11)
    table.to_csv(out / "physical_leads.csv.gz", index=False, compression=GZIP)
    pd.DataFrame(effect).to_csv(out / "sensitivity.csv", index=False)
    save_receipt(out, "receipt.json", code=sha_file(__file__), fit=sha_file(path / "receipt.json"),
                 future_selection_offline_only=True, new_native_denoises=0, new_confirmation_opened=0)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--role", choices=("measured","mixed"), default="measured")
    a = cli.parse_args()
    configure()
    torch.backends.cuda.matmul.allow_tf32 = False
    run(a.role)
