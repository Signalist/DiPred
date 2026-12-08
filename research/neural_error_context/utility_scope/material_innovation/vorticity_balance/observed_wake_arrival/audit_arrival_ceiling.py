"""Measure retrospective signed headroom of the already issued arrival directions."""

import pandas as pd
import torch

from acquire import CACHE
from acquire_poitiers import sha_file
from fit_horizon_state import save_receipt, verify
from measured_replay import EXPANDED, cache
from probe_arrival import CASE_KEYS, LEADS, OUT, ROOT, SITES, TINY, paired
from run_innovations import read_json


@torch.inference_mode()
def run():
    r = verify(OUT)
    issue = read_json(OUT / "issued.json")
    tensor = CACHE / issue["archive"]
    assert sha_file(tensor) == issue["tensor"] and issue["targets_read"] == 0
    issued = torch.load(tensor, map_location="cpu", weights_only=True)
    truth, stamp = cache(EXPANDED, "target.json")
    assert r["target"] == stamp
    y = truth["y"].double()
    e = y - issued["point"]
    active = e[:, :, :LEADS, :, SITES]
    reference = e.square().mean((1, 2, 3, 4))
    band = active.square().mean((1, 2, 3, 4))
    rows = pd.read_csv(OUT / "observed_hindcast.csv").query('arm == "upstream"')[CASE_KEYS].reset_index(drop=True)
    pieces = [rows.assign(arm="frozen_mixture", mse=reference.numpy(), band_mse=band.numpy())]
    for arm, d in issued["actions"].items():
        direction = d[:, :, :LEADS, :, SITES]
        covariance = (e*d).mean((1, 2, 3, 4))
        energy = d.square().mean((1, 2, 3, 4))
        amplitude = covariance / energy.clamp_min(TINY)
        error = (e - amplitude[:, None, None, None, None]*d).square()
        optimal = error.mean((1, 2, 3, 4))
        torch.testing.assert_close(reference - covariance.square()/energy, optimal, atol=1e-13, rtol=1e-12)
        denominator = active.flatten(1).norm(dim=1)*direction.flatten(1).norm(dim=1)
        similarity = (active*direction).flatten(1).sum(dim=1)/denominator.clamp_min(TINY)
        pieces.append(rows.assign(arm=arm, mse=optimal.numpy(), positive_sign=amplitude.gt(0).numpy(),
            oracle_amplitude=amplitude.numpy(), signed_cosine=similarity.numpy(),
            band_mse=error[:, :, :LEADS, :, SITES].mean((1, 2, 3, 4)).numpy(),
            reference_mse=reference.numpy(), band_share_of_error=(band/reference*LEADS/20*16/64).numpy()))
    data = pd.concat(pieces, ignore_index=True)
    out = ROOT / "ceiling"
    out.mkdir(exist_ok=True)
    data.to_csv(out / "by_window.csv", index=False)
    table = pd.DataFrame((*paired(data, "mse"), *paired(data, "band_mse")))
    table.to_csv(out / "paired.csv", index=False)
    save_receipt(out, "receipt.json", code=sha_file(__file__), probe=sha_file(OUT / "receipt.json"), target=stamp,
                 new_native_denoises=0, new_confirmation_opened=0, diagnostic_only=True)
    print(table.query("rate == 0")[["metric", "reference", "effect_pct", "group_lo", "group_hi"]]
          .round(6).to_string(index=False), flush=True)


if __name__ == "__main__":
    torch.set_num_threads(4)
    run()
