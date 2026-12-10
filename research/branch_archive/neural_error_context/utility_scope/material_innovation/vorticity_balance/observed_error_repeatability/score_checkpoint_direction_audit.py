"""Compare source-fitted scaling and isolated truth interventions at two fixed checkpoints."""
import pandas as pd

from acquire_poitiers import sha_file, write
from checkpoint_direction_audit import OUT
from regime_data import CENTER
from score_components import views,checked
from score_coverage import compare
from score_grouped import grouped_bounds


def main():
    cases = (
        ("causal", (("learned_unscaled",CENTER),("source_rescale",CENTER),("source_rescale","learned_unscaled"))),
        ("truth_only", tuple((a,b) for a in ("true_positive_amplitude","true_sign_fixed_energy","true_sign_and_amplitude")
                              for b in (CENTER,"learned_unscaled"))),
    )
    where=OUT/"score"
    where.mkdir(parents=True,exist_ok=True)
    for name,pairs in cases:
        data=checked(OUT,f"{name}_leads.csv.gz")
        out=[]
        for (scope,step),p in data.groupby(["scope","checkpoint"]):
            for view, rows, metrics in views(p):
                g=rows.assign(clock=rows.rate,label=rows.arm).groupby(
                     ["domain","group","file","clock","label"],as_index=False)[list(metrics)].mean()
                for a,b in pairs:
                    for m in metrics:
                        ci,n=grouped_bounds(g,m,a,b)
                        for row in compare(g,m,a,b):
                            if row["domain"]!="macro":
                                r=row["rate"]
                                out.append(dict(scope=scope,checkpoint=step,view=view,arm=a,reference=b,metric=m,
                                                groups=n,group_lo=ci[0,r],group_hi=ci[1,r],**row))
        result=pd.DataFrame(out)
        result.to_csv(where/f"{name}_paired.csv",index=False)
        cols=["scope","checkpoint","arm","reference","effect_pct","file_lo","file_hi"]
        print(name,result.query("rate==0 & view=='full' & metric=='mse' & scope=='original_endpoints'")[cols]
              .round(6).to_string(index=False),flush=True)
    write(where/"receipt.json",dict(code=sha_file(__file__),fit=sha_file(OUT/"receipt.json"),new_native_denoises=0,
                                    new_confirmation_opened=0,
                                    products={p.name:sha_file(p) for p in where.iterdir() if p.name!="receipt.json"}))


if __name__=="__main__":
    main()
