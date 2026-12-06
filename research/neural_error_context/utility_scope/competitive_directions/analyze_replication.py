"""Compare three independent seeds by original file and retain held condition outcomes."""
import pandas as pd

from analyze_alignment import paired
from score_directions import HERE


SEEDS = (42,7,109)
REFERENCE = ("strong_state","spatial","time_reversed","history","adapt_matrix","strong_H","ordinary_logit")
METRICS = ("mse","dynamic","lag1","lag4","first","late5","mean_field")
HIGH = ("8906.h5","9562.h5")


def run():
    sources = []
    for scope in ("all","cylinder_high"):
        pieces = []
        for seed in SEEDS:
            folder = HERE/(f"fit_{scope}" if seed == 42 else f"score_{scope}_seed{seed}")
            p = pd.read_csv(folder/"files.csv.gz")
            selected = p[p.center.eq("strong_state")]
            if scope == "cylinder_high":
                selected = selected[selected.domain.eq("numerical_cylinder") & selected.file.isin(HIGH)]
            assert set(selected.seed)=={seed}
            pieces.append(selected.assign(fit_scope=scope))
        sources.append(pd.concat(pieces,ignore_index=True))
    results = []
    raw = pd.concat(sources,ignore_index=True)
    raw.to_csv(HERE/"replicated_file_scores.csv.gz",index=False)
    for scope,table in raw.groupby("fit_scope"):
        if scope == "all":
            groups=[("all_source",table),*list(table.groupby("domain"))]
        else:
            groups=[("held_high_cylinder",table)]
        for domain,span in groups:
            for seed in (*SEEDS,"mean_risk"):
                files = span if seed=="mean_risk" else span[span.seed.eq(seed)]
                for metric in METRICS:
                    for ref in REFERENCE:
                        values = paired(files,metric,"arm","aligned",ref)
                        results.append(dict(fit_scope=scope,cohort=domain,seed=seed,ref=ref,metric=metric,**values))
    pd.DataFrame(results).to_csv(HERE/"replicated_intervals.csv",index=False)


if __name__ == "__main__":
    run()
