"""Aggregate repeated training seeds inside each physical file before computing paired intervals."""
import argparse
import json

import pandas as pd

from .parent_innovation_denoising_score import gain_difference
from .score_signed_field import PERIODS
from .train_source_patch_chart import R, TAG

COMPARISONS = (("energy_spatial","simple"),("energy_instant","simple"),("simple","no_corrector"),
               ("energy_spatial","no_corrector"),("energy_spatial","energy_instant"),
               ("energy_spatial","energy_as_instant"),("energy_spatial","blind_spatial"),
               ("energy_instant","blind_instant"),("blind_spatial","blind_instant"))
METRICS = ("mse","within","frame_difference","mean_field")
KEYS = ["dataset","panel","condition","file","origin","t","arm"]


def combine(seeds):
    tables,training = [],[]
    for seed in seeds:
        table = pd.read_csv(R/f"{TAG}_{seed}_windows.csv.gz")
        assert table.seed.eq(seed).all() and not table.duplicated(KEYS).any()
        budgets = json.loads((R/f"{TAG}_{seed}_audit.json").read_text())["training"]
        assert len({(v["calls"],v["schedule"],v["steps"]) for v in budgets.values()})==1
        training.append(budgets)
        tables.append(table.set_index(KEYS).sort_index())
    for ref in tables[1:]:
        assert tables[0].index.equals(ref.index)
    assert len({s["energy_spatial"]["source_asset_sha256"] for s in training})==1
    assert len({tuple(s["simple"]["fit_files"]) for s in training})==1
    data = sum(s[list(METRICS)] for s in tables)/len(tables)
    result, regimes = [],[]
    for (dataset,panel),group in data.reset_index().groupby(["dataset","panel"]):
        for lo,hi in PERIODS:
            selected = group[(group.t>=lo-1)&(group.t<hi)]
            if selected.empty or selected.t.max()!=hi-20:
                continue
            for metric in METRICS:
                matrix = selected.groupby(["condition","file","arm"])[metric].mean().unstack()
                re = matrix.groupby(level=0).mean()
                center = re.mean()
                for arm,control in COMPARISONS:
                    keys = dict(dataset=dataset,panel=panel,metric=metric,lo=lo,hi=hi,arm=arm,control=control)
                    paired = gain_difference((-matrix).assign(field_energy=matrix[control]),arm,control)
                    result.append(dict(**keys,value=center[arm],reference=center[control],seeds=len(seeds),**paired))
                    for condition,vals in re.iterrows():
                        regimes.append(dict(**keys,condition=condition,value=vals[arm],reference=vals[control],
                                            gain_pct=100*(1-vals[arm]/vals[control])))
    stem = TAG+"_replication_"+"_".join(map(str,seeds))
    pd.DataFrame(result).to_csv(R/(stem+"_paired.csv"),index=False)
    pd.DataFrame(regimes).to_csv(R/(stem+"_per_re.csv"),index=False)
    print(pd.DataFrame(result).query('panel=="paired400" and metric=="mse" and lo==21 and hi==200').to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds",type=int,nargs="+",default=[42,7])
    args=parser.parse_args()
    if len(set(args.seeds)) != len(args.seeds):
        raise ValueError("duplicate seed")
    combine(args.seeds)
