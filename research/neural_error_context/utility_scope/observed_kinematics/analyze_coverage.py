"""Relate changes in legal feature coverage to signed-direction transfer at file level."""
import pandas as pd
from scipy.stats import spearmanr

from fit_cadence import IDS
from fit_probe import SCOPES, targets
from kinematics_data import HERE


def run():
    line = []
    source = {}
    for scope in SCOPES:
        root = HERE / scope
        f = pd.read_csv(root / "physical_leads.csv.gz", usecols=IDS + ["group", "arm", "mse"])
        f = f.pivot_table(index=IDS+["group"], columns="arm", values="mse").reset_index()
        cov = pd.read_csv(root / "coverage.csv.gz")
        m = f.merge(cov, on=IDS, validate="one_to_one")
        assert len(m) == len(cov)
        source[scope] = m
    all_run = source["all"][IDS+["kinematic","coverage_distance","same_domain_coverage_distance"]]
    pair_keys = ["role", "domain", "file", "rate"]
    for scope, m in source.items():
        m = m.merge(all_run, on=IDS, suffixes=("", "_complete"), validate="one_to_one")
        s = m if scope in ("all", "matched_count") else m[targets(m, scope)]
        columns = ["kinematic", "base", "displaced", "oracle_native", "oracle_history", "history", "kinematic_complete",
                   "coverage_distance", "coverage_distance_complete", "same_domain_coverage_distance",
                   "same_domain_coverage_distance_complete"]
        a = s.groupby(pair_keys)[columns].mean().reset_index().assign(scope=scope)
        line.append(a)
    file = pd.concat(line)
    file["gain_vs_base"] = 100 * (1-file.kinematic / file.base)
    file["error_change_from_full"] = 100 * (file.kinematic / file.kinematic_complete-1)
    file["coverage_change"] = file.coverage_distance-file.coverage_distance_complete
    file["same_domain_coverage_change"] = file.same_domain_coverage_distance-file.same_domain_coverage_distance_complete
    file.to_csv(HERE / "coverage_by_file.csv", index=False)
    correlations = []
    for scope, part in file.groupby("scope"):
        for d, rows in part.groupby("domain"):
            pooled = rows.groupby("file").mean(numeric_only=True)
            if len(pooled) >= 5:
                a = pooled.coverage_distance if scope == "all" else pooled.coverage_change
                b = pooled.gain_vs_base if scope == "all" else pooled.error_change_from_full
                if a.nunique() > 1 and b.nunique() > 1:
                    c = spearmanr(a, b)
                    correlations.append(dict(scope=scope, domain=d, files=len(pooled), rho=c.correlation))
    pd.DataFrame(correlations).to_csv(HERE / "coverage_associations.csv", index=False)


if __name__ == "__main__":
    run()
