"""Verify that the preselected direct references are still optimizable and competitive."""
import pandas as pd
import torch

from acquire_poitiers import sha_file,write
from clean_direct import MODES,OUT as ANCHORS,STEPS,load,tensors
from coverage_data import Banks,ROOT
from run_innovations import read_json
from train_prefix import configure

OUT=ROOT/"anchor_check"


@torch.no_grad()
def main():
    configure()
    torch.set_num_threads(4)
    OUT.mkdir(exist_ok=True)
    bank=Banks()
    rows=[]
    for arm in MODES:
        for step in STEPS:
            m=load(arm,step)
            for tag,pack in bank.panels.items():
                table,data,refs=pack
                for j in range(0,len(table),12):
                    ids=list(range(j,min(j+12,len(table))))
                    x,b,r=tensors(pack,ids,arm)
                    out=m(x,b,r).cpu()
                    target=data["y"][ids]
                    cases={arm:out,**{k:refs[k][ids] for k in ("ordinary_logit","fixed_H","simple_refit","prior_final")}}
                    for key,p in cases.items():
                        error=(p-target).square().mean((1,2,3,4)).tolist()
                        rows.extend(dict(domain=a.domain,file=a.file,rate=a.rate,mse=v,step=step,
                                         anchor=arm,reference=key,split=tag) for a,v in zip(table.iloc[ids].itertuples(),error))
    df=pd.DataFrame(rows)
    df.to_csv(OUT/"windows.csv",index=False)
    keys=["anchor","split","domain","reference","step"]
    t=df.groupby([*keys,"rate","file"]).mse.mean().groupby(level=list(range(len(keys)+1))).mean()
    t.rename("mse").reset_index().to_csv(OUT/"domain_absolute.csv",index=False)
    q=t.reset_index()
    print(q.query("split=='held' & anchor=='native_direct' & reference in ['native_direct','ordinary_logit']").to_string(index=False),flush=True)
    write(OUT/"receipt.json",dict(code=sha_file(__file__),fits=sha_file(ANCHORS/"receipt.json"),rows=len(df),
          no_checkpoint_selection=True,new_native_denoises=0,
          products={p.name:sha_file(p) for p in OUT.iterdir() if p.name!="receipt.json"}))


if __name__=="__main__":
    main()
