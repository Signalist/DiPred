"""Compare complete source and held-file signed utility at both update budgets."""
import pandas as pd
import torch

from acquire_poitiers import sha_file,write
from fit_rotating import OUT as FIT,ROOT,STEPS,collect,model,prepare
from ridge_data import FOLDS,fold_arrays
from run_innovations import read_json
from sampling_context.score_context import boot,gain
from train_prefix import configure

OUT=ROOT/"generalization"
ARMS=("k4","k1","parallel","rotate_input")


@torch.no_grad()
def main():
    configure()
    torch.set_num_threads(4)
    OUT.mkdir(exist_ok=True)
    data,sources=prepare()
    screen=FIT/"screen"
    locator=screen/"receipt.json"
    manifest=read_json(locator)
    rows=[]
    for d,p in data.items():
        for fold,g in enumerate(FOLDS):
            fit,held=fold_arrays(p.rows,g)
            for step in STEPS:
                for arm in ARMS:
                    folder=screen/f"{d}_{fold}_42_{arm}"
                    assert manifest["fits"][folder.name]==sha_file(folder/"receipt.json")
                    net=model(folder,step)
                    for split,ix in (("source",fit),("held",held)):
                        for offset in range(0,len(ix),8):
                            ids=ix[offset:offset+8]
                            x,base,target=collect(p,arm,ids)
                            delta=net(*x,arm)[0]
                            residual=target-base
                            item=torch.stack((residual.square().mean((1,2,3,4)),(residual-delta).square().mean((1,2,3,4)),
                                              (delta*residual).mean((1,2,3,4)),delta.square().mean((1,2,3,4))),1)
                            for j,z in zip(ids,item.cpu().tolist()):
                                q=p.rows[j]
                                label={k:q[k] for k in ("file","group","rate","origin","boundary")}
                                rows.append(dict(label,domain=d,fold=fold,stage=step,arm=arm,split=split,
                                                 before=z[0],after=z[1],dot=z[2],energy=z[3]))
    raw=pd.DataFrame(rows)
    raw.to_csv(OUT/"windows.csv",index=False)
    results=[]
    for (d,s,a,split),v in raw.groupby(["domain","stage","arm","split"]):
        key=["group","file"]
        t=v.groupby(key)[["before","after","dot","energy"]].mean()
        f=t.mean()
        p=boot(t[["after","before"]],gain)
        results.append(dict(domain=d,step=s,arm=a,split=split,**p,
                            twice_align_pct=200*f["dot"]/f.before,increment_energy_pct=100*f.energy/f.before))
    tab=pd.DataFrame(results)
    tab.to_csv(OUT/"paired.csv",index=False)
    print(tab.query("arm=='k4'")[["domain","step","split","effect_pct","twice_align_pct","increment_energy_pct"]].to_string(index=False),flush=True)
    write(OUT/"receipt.json",dict(code=sha_file(__file__),fit=sha_file(locator),sources=sources,rows=len(raw),new_denoises=0,
          products={p.name:sha_file(p) for p in OUT.iterdir() if p.name!="receipt.json"}))


if __name__=="__main__":
    main()
