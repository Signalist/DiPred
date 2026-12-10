"""Recover the registered training-window activations from the same native trajectories."""

import argparse
from pathlib import Path

import pandas as pd
import torch

from acquire import CACHE
from acquire_poitiers import sha_file
from fit_horizon_state import save_receipt, verify
from hidden_cache import Capture, HiddenArchive, RECORD, tensor_keys
from issue_prospective_band import TIMES
from prepare_density import ISSUED, REGISTRATION, verified
from run_innovations import read_json
from train_prefix import configure

ROOT = Path(__file__).resolve().parent
CACHE_RECORD = ROOT / "density_capture"


def data():
    assert read_json(ISSUED)["targets_read"] == 0
    assert read_json(ISSUED)["new_confirmation_opened"] == 0
    assert read_json(REGISTRATION)["native_steps"] == TIMES
    observed = verified(ISSUED, "issued")
    rows = pd.DataFrame(observed["rows"])
    keys = tensor_keys(observed["x"])
    assert len(set(keys)) == len(rows) == 128 and rows.file.nunique() == 16
    assert rows.groupby(["file", "boundary"]).rate.agg(lambda v: sorted(v)).map(lambda x: x == [1, 2]).all()
    return observed, rows, keys


def read_capture():
    proof = verify(CACHE_RECORD)
    assert proof["source"] == sha_file(ISSUED) and not proof["targets_read"]
    path = CACHE / proof["cache"]
    assert proof["tensor"] == sha_file(path)
    result = torch.load(path, map_location="cpu", weights_only=True)
    assert len(result["keys"]) == len(result["clean"]) == len(result["hidden"]) == proof["windows"]
    return result


@torch.no_grad()
def run(smoke):
    issued, meta, keys = data()
    base = HiddenArchive()
    missing = [i for i,k in enumerate(keys) if k not in base.index]
    present = [i for i,k in enumerate(keys) if k in base.index]
    print(f"{len(missing)} density windows require stage features, {len(present)} already captured", flush=True)
    if not smoke and (CACHE_RECORD/"receipt.json").exists():
        read_capture()
        return
    f = Capture() if missing else None
    checks, clean, hidden, selected = [], {}, {}, []
    for step, use in enumerate(missing[:8] if smoke else missing):
        selected.append(use)
        if len(selected) < 8 and step+1 < (min(8, len(missing)) if smoke else len(missing)):
            continue
        x = issued["x"][selected].cuda().contiguous()
        b, p, z = f(x)
        error = (b-issued["native"][selected].to(x)).square().mean((1, 2, 3, 4)).sqrt().cpu()
        assert error.max() < 2e-4, error.max().item()
        for n, p_, z_, drift in zip(selected, p.cpu().half(), z.cpu().half(), error):
            clean[n], hidden[n] = p_, z_
            checks.append(dict(index=n, source="trajectory", native_rms_m_s=drift.item()))
        print(f"verified {len(clean)}/{len(missing)} missing windows with the original four stages", flush=True)
        selected = []
    if smoke:
        return
    for i in present:
        j = base.index[keys[i]]
        clean[i], hidden[i] = base.clean[j], base.hidden[j]
        checks.append(dict(index=i, source="registered_cache", native_rms_m_s=None))
    meta = meta.join(pd.DataFrame(checks).set_index("index")).assign(input_sha256=keys)
    ident = sha_file(ISSUED)[:20]
    location = CACHE / f"native_density_stage_features_{ident}.pt"
    temporary = location.with_suffix(".partial")
    torch.save(dict(keys=keys, clean=torch.stack([clean[i] for i in range(len(keys))]),
                    hidden=torch.stack([hidden[i] for i in range(len(keys))])), temporary)
    temporary.replace(location)
    CACHE_RECORD.mkdir(exist_ok=True)
    meta.to_csv(CACHE_RECORD/"windows.csv", index=False)
    save_receipt(CACHE_RECORD, "receipt.json", code=sha_file(__file__), source=sha_file(ISSUED),
                 backbone_weights=read_json(RECORD/"receipt.json")["identity"]["native_weight_sha256"],
                 prior_capture=sha_file(RECORD/"receipt.json"), cache=location.name, tensor=sha_file(location),
                 stages=TIMES, windows=len(keys), targets_read=0, new_confirmation_opened=0,
                 new_native_denoises=len(missing)*len(TIMES))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--smoke", action="store_true")
    configure()
    torch.backends.cuda.matmul.allow_tf32 = False
    run(cli.parse_args().smoke)
