"""Separate upstream waveform quality from removing the existing forecast directions."""

import pandas as pd
import torch

from acquire import CACHE
from acquire_poitiers import sha_file, write
from expanded_velocity_replay import ANCHOR_LABEL, read_issued
from fit_horizon_state import save_receipt, verify
from measured_replay import EXPANDED, cache
from probe_arrival import CASE_KEYS, LEADS, OUT, ROOT, SITES, TINY, donors, paired
from run_innovations import read_json

DEST = ROOT / "representation"


@torch.inference_mode()
def issue():
    source = verify(OUT)
    r = read_json(OUT / "issued.json")
    data = CACHE / r["archive"]
    assert source["issue"] == sha_file(OUT / "issued.json") and sha_file(data) == r["tensor"]
    original = torch.load(data, map_location="cpu", weights_only=True)
    parent, _, _ = read_issued()
    past, stamp = cache(EXPANDED, "observed.json")
    assert stamp == r["observations"]
    hindcast = pd.read_csv(OUT / "observed_hindcast.csv").query('arm == "upstream"').reset_index(drop=True)
    assert hindcast[CASE_KEYS].equals(pd.DataFrame(parent["rows"])[CASE_KEYS])
    p = original["point"][:, :, :LEADS, :, SITES]
    prior = pd.read_csv(OUT / "observed_hindcast.csv")
    persist = hindcast.assign(arm="last_observed", mse=hindcast.persistence_mse)
    destination = pd.concat((prior, persist), ignore_index=True)
    DEST.mkdir(exist_ok=True)
    pd.DataFrame(paired(destination, "mse")).to_csv(DEST / "observed_tail_paired.csv", index=False)
    values = [donors(v.double(), int(sign))[0]["upstream"]
              for v, sign in zip(past["x"], hindcast.streamwise_sign)]
    raw = torch.stack(values)
    raw = raw - raw.mean(dim=2, keepdim=True)
    damp = p.mean(dim=2, keepdim=True) - p
    package = dict(raw_waveform=raw, velocity_difference=raw+damp, damping=damp,
                   upstream=original["actions"]["upstream"][:, :, :LEADS, :, SITES])
    path = CACHE / f"wake-arrival-representation-{sha_file(__file__)[:16]}.pt"
    torch.save(package, path)
    write(DEST / "issued.json", dict(code=sha_file(__file__), probe=sha_file(OUT / "receipt.json"), archive=path.name,
                                    tensor=sha_file(path), observed=stamp, future_reads=0))


@torch.inference_mode()
def score():
    r = read_json(DEST / "issued.json")
    book = verify(OUT)
    path = CACHE / r["archive"]
    assert r["code"] == sha_file(__file__) and r["probe"] == sha_file(OUT / "receipt.json")
    assert sha_file(path) == r["tensor"] and r["future_reads"] == 0
    points, _, _ = read_issued()
    fields = torch.load(path, weights_only=True, map_location="cpu")
    y, stamp = cache(EXPANDED, "target.json")
    assert stamp == book["target"]
    residual = y["y"].double() - points["predictions"][ANCHOR_LABEL].double()
    band = residual[:, :, :LEADS, :, SITES].flatten(1)
    baseline = residual.square().mean((1, 2, 3, 4))
    denom = residual[0].numel()
    length = fields["upstream"].flatten(1).norm(dim=1)
    base_band = band.square().mean(1)
    meta = pd.DataFrame(points["rows"])[CASE_KEYS]
    values = [meta.assign(arm="frozen_mixture", mse=baseline.numpy(), band_mse=base_band.numpy(),
                          oracle_mse=baseline.numpy())]
    for arm, f in fields.items():
        z = f.flatten(1)
        raw_norm = z.norm(dim=1)
        z = z * (length/raw_norm.clamp_min(TINY))[:, None]
        fixed_band = (band-z).square().mean(1)
        aligned = (band*z).sum(1)
        power = z.square().sum(1)
        error = baseline + (power-2*aligned)/denom
        ideal = baseline - aligned.square()/power.clamp_min(TINY)/denom
        values.append(meta.assign(arm=arm, mse=error.numpy(), band_mse=fixed_band.numpy(), oracle_mse=ideal.numpy(),
                                  raw_direction_rms=(raw_norm/band.size(1)**0.5).numpy(),
                                  cosine=(aligned/(length*band.norm(dim=1)).clamp_min(TINY)).numpy()))
    raw = pd.concat(values, ignore_index=True)
    stats = pd.DataFrame(pair for k in ("mse", "band_mse", "oracle_mse") for pair in paired(raw, k))
    raw.to_csv(DEST / "scores.csv", index=False)
    stats.to_csv(DEST / "paired.csv", index=False)
    save_receipt(DEST, "receipt.json", issue=sha_file(DEST / "issued.json"), target=stamp,
                 new_native_denoises=0, independent_confirmation_opened=0)
    print(stats.query("rate == 0")[["metric", "reference", "effect_pct", "group_lo", "group_hi"]]
          .round(6).to_string(index=False), flush=True)


if __name__ == "__main__":
    torch.set_num_threads(4)
    issue()
    score()
