"""Locate the full-versus-history error gap along already issued forecast differences."""

from pathlib import Path

import numpy as np
import pandas as pd
import torch

from issue_prospective_band import ISSUE, paths, validate_issue
from kinematics_data import digest
from register_prospective_band import HERE
from run_innovations import KEYS, read_json, write
from score_prospective_band import TARGET


def main():
    torch.set_num_threads(4)
    source, target = paths()
    validate_issue(source)
    receipt = read_json(TARGET)
    assert receipt["issue"] == digest(ISSUE) and receipt["tensor"] == digest(target)
    # Local forecast cache with its issuance SHA verified above.
    issued = torch.load(source, map_location="cpu", weights_only=False)
    y = torch.load(target, map_location="cpu", weights_only=True)["y"].double()
    index = pd.DataFrame(issued["rows"])[list(KEYS)]
    raw = []
    for seed, p in issued["predictions"].items():
        full, strict, a, h = (p[k].double() for k in ("full", "strict_full", "strong_native", "strict_history"))
        e = y - (full + strict)/2
        anchor = a - h
        subsequent = (full - a) - (strict - h)
        inner = lambda delta: (2*e*delta).mean((1, 3, 4))
        gap = ((strict-y).square() - (full-y).square()).mean((1, 3, 4))
        c, d = inner(anchor), inner(subsequent)
        torch.testing.assert_close(c+d, gap, rtol=1e-10, atol=1e-12)
        for lead in range(20):
            raw.append(index.assign(seed=int(seed), lead=lead+1, gap=gap[:, lead].numpy(),
                                    anchor=c[:, lead].numpy(), subsequent=d[:, lead].numpy()))
    loc = HERE / "attribution"
    loc.mkdir(exist_ok=True)
    table = pd.concat(raw, ignore_index=True)
    table.to_csv(loc / "lead_components.csv.gz", index=False, compression={"method": "gzip", "mtime": 0})
    results = []
    for rate in (0, 1, 2):
        split = table if rate == 0 else table[table.rate.eq(rate)]
        for scope, t in (("all", split), ("first5", split[split.lead.le(5)]), ("last5", split[split.lead.ge(16)])):
            for seed in (0, *sorted(t.seed.unique())):
                block = t if seed == 0 else t[t.seed.eq(seed)]
                p = block.groupby("file")[["gap", "anchor", "subsequent"]].mean()
                rng = np.random.default_rng(541)
                draws = rng.integers(len(p), size=(3000, len(p)))
                data = p.to_numpy()
                lo, hi = np.quantile(data[draws].mean(1), [.025, .975], axis=0)
                for i, (name, avg) in enumerate(p.mean().items()):
                    results.append(dict(rate=rate, scope=scope, seed=seed, component=name, physical_mse=avg,
                                        file_lo=lo[i], file_hi=hi[i], files=len(p)))
    pd.DataFrame(results).to_csv(loc / "summary.csv", index=False)
    write(loc / "receipt.json", dict(code=digest(Path(__file__)), issue=digest(ISSUE), target=digest(TARGET),
                                    products={k: digest(loc/k) for k in ("lead_components.csv.gz", "summary.csv")},
                                    identity="2*(y-(full+strict_full)/2)*(full-strict_full)",
                                    anchor="strong_native minus strict_history",
                                    interpretation="symmetric output decomposition, no causal substitution",
                                    native_denoises=0, independent_confirmation_opened=0))


if __name__ == "__main__":
    main()
