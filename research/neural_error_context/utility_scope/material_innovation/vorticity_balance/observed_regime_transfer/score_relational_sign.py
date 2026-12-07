"""Score the matched temporal correspondence control and projected signs."""
import argparse

import pandas as pd
from PIL import Image

from acquire_poitiers import sha_file,write
from analyze_alignment import render
from fit_regime_probe import OUT as BASE,STEPS
from fit_relational_sign import ARMS,OUT as FIT
from regime_data import CENTER,HISTORY,ROOT
from score_components import checked
from score_regime_probe import orient,related_scores
from score_signed_state import exact,signed

OUT=ROOT/"relation_score"
LABELS={CENTER:"Released DiPred forecast",HISTORY:"Strict history","native":"Native DiPred",
       "direct_signed":"Signed correspondence","direct_abs":"Magnitude of correspondence",
       "shifted_support":"Shifted support correspondence","relation_off":"No new correspondence"}


def main(seed):
    folder=FIT/str(seed)
    p=checked(folder,"physical_leads.csv.gz")
    s=checked(folder,"signed_leads.csv.gz")
    r=checked(folder,"signed_tiles.csv.gz")
    old=checked(BASE/str(seed),"physical_leads.csv.gz")
    old=old[old.arm.isin(("signed","source_tile_mean"))].copy()
    old.loc[old.arm.eq("signed"),"arm"]="prior_signed"
    x=pd.concat((p,old),ignore_index=True)
    refs=(CENTER,HISTORY,"native","simple_refit","strong_direct","ordinary_ridge","empirical","prior_signed","source_tile_mean")
    pairs=tuple(("direct_signed",b) for b in (*ARMS[1:],*refs))+tuple((a,CENTER) for a in ARMS[1:])
    table=pd.DataFrame(related_scores(x,str(seed),pairs))
    dest=OUT/str(seed)
    dest.mkdir(parents=True,exist_ok=True)
    table.to_csv(dest/"paired.csv",index=False)
    signed(s).to_csv(dest/"signed_summary.csv",index=False)
    file,agg=orient(r)
    file.to_csv(dest/"orientation_by_file.csv",index=False)
    agg.to_csv(dest/"orientation.csv",index=False)
    v=[]
    for rate,block in p[p.arm.isin(LABELS)&p.checkpoint.isin((0,STEPS[-1]))].groupby("rate"):
        c=block.groupby(["file","arm","lead"]).mse.mean().groupby(level=["arm","lead"]).mean().unstack("arm")
        assert c.index.tolist()==list(range(1,21))
        render(c,LABELS,dest/f"relation_rate{rate}")
        v.append(c.reset_index().assign(rate=rate))
    pd.concat(v,ignore_index=True).to_csv(dest/"curves.csv",index=False)
    imgs=list(dest.glob("*.png"))
    assert len(imgs)==4 and all(Image.open(i).size==(1500,600) for i in imgs)
    write(dest/"receipt.json",dict(code=sha_file(__file__),fit=sha_file(folder/"receipt.json"),
        old=sha_file(BASE/str(seed)/"receipt.json"),decomposition=exact(p,s),
        new_native_denoises=0,new_confirmation_opened=0,
        products={f.name:sha_file(f) for f in dest.iterdir() if f.name!="receipt.json"}))
    print(table.query("metric=='mse' & view=='full'").loc[:,[
        "checkpoint","arm","reference","rate","effect_pct","file_lo","file_hi"]].round(5).to_string(index=False),flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--seed",type=int,default=42)
    main(cli.parse_args().seed)
