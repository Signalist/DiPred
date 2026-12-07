"""Score mean and time-varying directions across matched source folds."""
import pandas as pd

from acquire_poitiers import sha_file, write
from coverage_directions import SECOND
from dynamic_direction_split import OUT, PARTS
from regime_data import CENTER
from score_components import checked
from score_orthogonal_confidence import comparisons


def main():
    dest=OUT/"score"
    dest.mkdir(parents=True,exist_ok=True)
    seeds=(42,7,109)
    profiles = (*PARTS,"both")
    pairs = [(f"{p}_{a}",b) for p in profiles for a in SECOND for b in (CENTER,f"{p}_first")]
    pairs.extend((f"{p}_excitation",f"{p}_{a}") for p in profiles for a in SECOND if a!="excitation")
    pairs.extend((f"{p}_first",CENTER) for p in profiles)
    for name in ("causal","truth_only"):
        data=pd.concat([checked(OUT/str(seed),f"{name}_leads.csv.gz") for seed in seeds],ignore_index=True)
        result=comparisons(data,pairs)
        result.to_csv(dest/f"{name}_paired.csv",index=False)
        cols=["scope","arm","reference","metric","effect_pct","file_lo","file_hi","group_lo","group_hi"]
        for p,metric in (("mean","mean_field"),("dynamics","dynamic")):
            selected=result.query("rate==0 & checkpoint==480 & view=='full' & metric==@metric")
            selected=selected[(selected.arm==f"{p}_excitation") & selected.reference.isin((f"{p}_first",f"{p}_initialization"))]
            print(name,p,selected[cols].round(6).to_string(index=False),flush=True)
    write(dest/"receipt.json",dict(code=sha_file(__file__),fits={str(seed):sha_file(OUT/str(seed)/"receipt.json") for seed in seeds},
                                   new_native_denoises=0,new_confirmation_opened=0,
                                   products={f.name:sha_file(f) for f in dest.iterdir() if f.name!="receipt.json"}))


if __name__=="__main__":
    main()
