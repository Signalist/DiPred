"""Score independently retrained fixed-view variants on each physical clock."""

import pandas as pd

from kinematics_data import digest
from sampling_context.train_context import HERE, RESULT, read_json, write
from score_context import FIELDS, METRICS, boot, gain, interaction, load

SCOPES = ("full","sparse_short","last_only")


def point_sets():
    frames, pins, draws = [],{},None
    for name in SCOPES:
        root = RESULT / f"fixed_{name}_{name}_42"
        marker = read_json(root/"fixed_receipt.json")
        assert marker["input_context"]==name and marker["model_receipt"]==digest(root/"receipt.json")
        pins[name] = digest(root/"fixed_receipt.json")
        table = pd.read_csv(root/"fit_draws.csv")
        assert set(table.context)=={name}
        table = table.drop(columns="context")
        if draws is None:
            draws = table
        else:
            assert draws.equals(table)
        p = load([root])
        p = p.loc[p.context.eq(name)|p.context.eq("reference")& (name=="full")].copy()
        frames.append(p)
    return pd.concat(frames,ignore_index=True),pins


def compare(point, scope, metrics):
    result = []
    for (panel,rate,checkpoint),part in point.groupby(["panel","rate","checkpoint"]):
        for metric in metrics:
            f = part.groupby(["group","file","context","arm"])[metric].mean().unstack(["context","arm"])
            def estimate(name, cols, estimator=gain):
                return dict(panel=panel,rate=rate,checkpoint=checkpoint,scope=scope,metric=metric,
                            comparison=name,**boot(f[list(cols)],estimator))
            for context in SCOPES:
                for rival in ("native_parallel","history_recurrent"):
                    result.append(estimate(f"{context}:native_recurrent/{rival}",
                                           ((context,"native_recurrent"),(context,rival))))
                for base in ("spatial_midpoint","frozen_calibrated","prior_final","simple_refit"):
                    result.append(estimate(f"{context}:native_recurrent/{base}",
                                           ((context,"native_recurrent"),("reference",base))))
            for long,short in (("full","sparse_short"),("sparse_short","last_only"),("full","last_only")):
                for arm in ("native_recurrent","native_parallel","history_recurrent"):
                    result.append(estimate(f"{long}-{short}:{arm}",((long,arm),(short,arm))))
                for rival in ("native_parallel","history_recurrent"):
                    result.append(estimate(f"{long}-{short}:interaction/{rival}",
                                           ((long,"native_recurrent"),(long,rival),
                                            (short,"native_recurrent"),(short,rival)),interaction))
    return result


def score():
    point,pins = point_sets()
    out = HERE/"fixed_results"
    out.mkdir(exist_ok=True)
    keys = ["panel","group","file","rate","context","arm","checkpoint","seed"]
    f = point.groupby(keys)[list(METRICS+FIELDS)].mean().reset_index()
    f.to_csv(out/"files.csv",index=False)
    equal = point[(point.rate.eq(1)&point.lead.mod(2).eq(0))|(point.rate.eq(2)&point.lead.le(10))]
    combined = compare(f,"whole",METRICS)+compare(equal,"common_clock",("mse",))
    p = pd.DataFrame(combined)
    p.to_csv(out/"paired.csv",index=False)
    write(out/"receipt.json",dict(code=digest(HERE/"score_fixed.py"),runs=pins,matched_file_draws=True,
         panels=sorted(f.panel.unique()),physical_leads=len(point),
         artifacts={v:digest(out/v) for v in ("files.csv","paired.csv")},
         independent_confirmation_opened=0,new_native_denoises=0))
    print(len(p),"independently refitted fixed-view comparisons",flush=True)


if __name__=="__main__":
    score()
