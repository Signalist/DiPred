"""Independently recompute archive identities, units, pairing and full-lead scores."""

import json
import struct

import numpy as np
import pandas as pd
import torch

from acquire import HERE, SEEDS, fingerprint, paths, weight_identity
from analyse import HEAD, MEASURES
from analyze_alignment import paired
from kinematics_data import digest


def read(name):
    return json.loads((HERE/name).read_text())


def main():
    freeze = read("freeze.json")
    issue = read("issue.json")
    target = read("target.json")
    result = read("results_receipt.json")
    assert len(freeze["source_data"]) == 9
    assert freeze["source_models"] == weight_identity()
    assert all(r["confirmation_files_opened"] == 0 for r in (issue, result))
    assert result["native_calls"] == issue["native_calls"] == 144
    assert freeze["native_denoising_steps"] == [99,66,33,0]
    assert all(freeze["method"][p] == digest(HERE/p) for p in freeze["method"])
    assert result["frozen"] == issue["freeze_sha256"] == digest(HERE/"freeze.json")
    assert digest(HERE/"issued.csv") == issue["observation_ledger_sha256"]
    issued_path,target_path = paths()
    assert digest(issued_path) == target["issued_sha256"] == result["first_issue"]
    assert digest(target_path) == target["target_sha256"] == result["targets"]
    p = torch.load(issued_path,map_location="cpu",weights_only=False)
    y = torch.load(target_path,map_location="cpu",weights_only=False)
    assert torch.equal(y["y"][::2,:,1::2],y["y"][1::2,:,:10])
    assert len({(r["file"],r["boundary"]) for r in p["rows"]}) == target["exact_clock_pairs"] == 18
    assert all(r["steps"] == [99,66,33,0] and r["denoises"] == 4 for r in p["rows"])
    assert all(fingerprint(v) == r["x_sha256"] for v, r in zip(p["x"],p["rows"]))
    assert all(fingerprint(v) == r["target_sha256"] for v,r in zip(y["y"],y["rows"]))
    raw = pd.read_csv(HERE/"physical_leads.csv.gz",low_memory=False)
    assert len(raw) == result["raw_rows"] == len(p["prediction"])*36*20
    assert sorted(raw[raw.arm.eq(HEAD)].seed.unique()) == sorted(SEEDS)
    keys = ["domain","role","panel","group","file","boundary","rate","arm","seed"]
    assert raw.groupby(keys).lead.nunique().eq(20).all()
    a = raw.groupby(keys).mse.mean().sort_index()
    b = raw.assign(full=raw.mean_field+raw.dynamic).groupby(keys).full.first().sort_index()
    assert np.allclose(a,b,rtol=2e-6,atol=2e-10)
    candidate = (p["prediction"]["native_material__42"]-y["y"]).square().mean((1,3,4))
    expect = [(r["file"],r["boundary"],r["rate"]) for r in p["rows"]]
    sample = raw[raw.arm.eq(HEAD)&raw.seed.eq(42)].set_index(["file","boundary","rate","lead"]).mse
    for j,key in enumerate(expect):
        values = sample.loc[key].sort_index().to_numpy()
        assert np.allclose(candidate[j].numpy(),values,rtol=2e-7,atol=1e-10)
    by_file = raw.groupby([k for k in keys if k!="seed"]).mse.mean().reset_index().groupby(
        [k for k in keys if k not in ("seed","boundary")]).mse.mean()
    files = pd.read_csv(HERE/"files.csv").set_index(list(by_file.index.names))
    assert np.allclose(files.loc[by_file.index,"mse"],by_file,rtol=2e-7,atol=1e-10)
    report = pd.read_csv(HERE/"paired.csv").query('metric=="mse" and comparison=="all_files"')
    for row in report.itertuples():
        data = files.reset_index()
        m = paired(data[data.arm.isin((HEAD,row.reference))],"mse","arm",HEAD,row.reference)
        assert abs(m["gain"]-row.gain)<2e-5 and m["trajectories"]==9
    aud = read("content_audit.json")
    overlap = pd.read_csv(HERE/"content_matches.csv")
    assert len(overlap) == aud["matches"]
    assert result["completely_new_exact_content_files"] == 9-overlap.extension_file.nunique()
    imgs = sorted(HERE.glob("controlled_transfer_rate*.png"))
    assert len(imgs)==4
    for path in imgs:
        with path.open("rb") as f:
            w,h=struct.unpack(">II",f.read(24)[16:24])
        assert 2*w==5*h
    print("Verified the nine-file frozen replay, 144 native denoising calls, 180 matching physical targets, "
          f"and {len(raw)} actual scored leads.")


if __name__=="__main__":
    main()
