"""Measure where already issued numerical and measured forecast corrections lose net utility."""

import pandas as pd
import torch

from acquire_poitiers import HERE, sha_file, write
from issue_prospective_band import paths as numeric_paths, validate_issue as verify_numeric
from matched_modality import ISSUE, TARGET, paths as measured_paths, validate as verify_measured
from run_innovations import read_json

OUT = HERE / "modality_attribution"
COMMON = (("full","fit_blend"), ("fit_blend","ordinary_ridge"), ("full","ordinary_ridge"))
MEASURED = (*COMMON, ("rec_aligned","par_aligned"), ("rec_aligned","rec_reflected"))


def report(domain, issue, label, pairs, seed_key):
    y = label["y"].double()
    values = []
    for seed, p in issue[seed_key].items():
        ps = {**issue["shared"], **p}
        for test, ref in pairs:
            e = (y-ps[ref]).double()
            d = (ps[test]-ps[ref]).double()
            stats = {}
            for k, error, correction in (("whole",e,d), ("mean",e.mean(2),d.mean(2)),
                                          ("dynamic",e-e.mean(2,keepdim=True),d-d.mean(2,keepdim=True))):
                axes = tuple(range(1,error.ndim))
                baseline = error.square().mean(axes)
                power = correction.square().mean(axes)
                dot = (error*correction).mean(axes)
                exact = baseline-(error-correction).square().mean(axes)
                torch.testing.assert_close(exact,2*dot-power,atol=1e-12,rtol=1e-10)
                alpha = (dot/power.clamp_min(1e-20)).clamp(0,1)
                stats[k] = torch.stack((baseline,2*dot,power,exact,alpha,2*alpha*dot-alpha.square()*power),1)
            torch.testing.assert_close(stats["whole"][:,:4],stats["mean"][:,:4]+stats["dynamic"][:,:4],atol=1e-12,rtol=1e-10)
            for k, matrix in stats.items():
                for row, v in zip(issue["rows"],matrix.tolist()):
                    vcol = dict(zip(("reference_mse","twice_alignment","energy","net","target_assisted_scale","oracle_net"),v))
                    values.append(dict(domain=domain, file=row["file"], group=row["group"], origin=row["origin"],
                                       rate=row["rate"], seed=int(seed), arm=test, reference=ref, part=k, **vcol))
    return pd.DataFrame(values)


def main():
    torch.set_num_threads(4)
    real, ry = measured_paths()
    verify_measured(real)
    r = read_json(TARGET)
    assert r["issue"] == sha_file(ISSUE) and r["tensor"] == sha_file(ry)
    truth = torch.load(ry,map_location="cpu",weights_only=True)
    measures = report("measured",torch.load(real,map_location="cpu",weights_only=False),truth,MEASURED,"pred")
    del truth
    num, ny = numeric_paths()
    verify_numeric(num)
    target_path = HERE.parent/"prospective_full_band"/"target.json"
    previous = read_json(target_path)
    assert previous["tensor"] == sha_file(ny)
    simulation = report("numerical",torch.load(num,map_location="cpu",weights_only=False),
                        torch.load(ny,map_location="cpu",weights_only=True),COMMON,"predictions")
    raw = pd.concat([simulation,measures],ignore_index=True)
    OUT.mkdir(exist_ok=True)
    raw.to_csv(OUT/"windows.csv.gz",index=False,compression={"method":"gzip","mtime":0})
    metrics = ["reference_mse","twice_alignment","energy","net","oracle_net"]
    grouped = raw.groupby(["domain","part","arm","reference","file","rate"])[metrics].mean()
    output = []
    for scope, table in ((0,grouped.groupby(level=["domain","part","arm","reference","file"]).mean()),
                         (1,grouped.xs(1,level="rate")), (2,grouped.xs(2,level="rate"))):
        result = table.groupby(level=["domain","part","arm","reference"]).mean().reset_index()
        output.append(result.assign(rate=scope, net_pct=100*result.net/result.reference_mse,
                                    oracle_pct=100*result.oracle_net/result.reference_mse))
    pd.concat(output,ignore_index=True).to_csv(OUT/"summary.csv",index=False)
    write(OUT/"receipt.json",dict(code=sha_file(__file__), measured_target=sha_file(TARGET),
          numerical_target=sha_file(target_path), native_denoises=0, oracle_scope="diagnostic_only",
          products={p.name:sha_file(p) for p in OUT.iterdir() if p.name!="receipt.json"}))


if __name__=="__main__":
    main()
