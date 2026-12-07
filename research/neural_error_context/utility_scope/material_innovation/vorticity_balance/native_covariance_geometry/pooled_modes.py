"""Compare local native directions with a same-rate covariance from other originals."""
import pandas as pd
import torch

from acquire_poitiers import sha_file,write
from confirm_geometry import without_history
from diagnose_covariance import RANK,col,coarse,fit_references,oracle,projector,settled
from issue_draws import ROOT,cache
from ridge_data import FOLDS,fold_arrays
from run_innovations import read_json
from sampling_context.score_context import boot,gain
from spectral_phase_data import load as panels

OUT=ROOT/"pooled"


@torch.no_grad()
def main():
    OUT.mkdir(exist_ok=True)
    torch.set_num_threads(4)
    n=read_json(ROOT/"issue.json")
    archive,_=panels()
    records=[]
    for domain,p in archive.items():
        path=cache(domain)
        assert n["sources"][domain]["fingerprint"]==sha_file(path)
        z=torch.load(path,map_location="cpu",weights_only=False)
        i=z["indices"]
        identity=z["rows"]
        rates=torch.tensor([a["rate"] for a in identity])
        y=p.target[i].cpu()
        base=p.base[i].cpu()
        e=coarse(settled(y-base)).cuda()
        h,_=projector(fit_references(p,i))
        hp=oracle(h,e)
        for rep,a in enumerate(z["draws"].cuda().double()):
            c=a-a.mean(1,keepdim=True)
            mat=col(settled(c))
            local,_=projector(c)
            for fold,g in enumerate(FOLDS):
                source,target=fold_arrays(identity,g)
                assert set(identity[i]["file"] for i in source).isdisjoint(identity[i]["file"] for i in target)
                for rate in (1,2):
                    ids=[i for i in source if rates[i]==rate]
                    test=[i for i in target if rates[i]==rate]
                    fit=mat[ids].flatten(0,3)
                    w,b=torch.linalg.eigh(fit.T@fit)
                    pooled=b[:,-RANK:].T[None,None,None,:].expand(len(test),*mat.shape[1:3],-1,-1)
                    proposed=dict(local=local[test],pooled=pooled)
                    for mode,v in proposed.items():
                        sole=base[test]+oracle(v,e[test])
                        joint=base[test]+hp[test]+oracle(without_history(v,h[test]),e[test])
                        for arm,m in (("sole",sole),("joint",joint)):
                            error=(m-y[test]).double().square().mean((1,3,4))
                            for k,row in zip(test,error.tolist()):
                                tag={u:identity[k][u] for u in ("file","origin","rate","group","boundary")}
                                records.extend(dict(tag,domain=domain,repeat=rep,fold=fold,mode=mode,arm=arm,lead=j,mse=x)
                                               for j,x in enumerate(row,1))
    q=pd.DataFrame(records)
    q.to_csv(OUT/"leads.csv.gz",index=False)
    effects=[]
    for (d,rep,arm),a in q.groupby(["domain","repeat","arm"]):
        pair=a.groupby(["group","file","mode"]).mse.mean().unstack()
        effects.append(dict(domain=d,repeat=rep,arm=arm,**boot(pair[["local","pooled"]],gain)))
    t=pd.DataFrame(effects)
    t.to_csv(OUT/"paired.csv",index=False)
    print(t[["domain","repeat","arm","effect_pct","file_lo","file_hi"]].to_string(index=False),flush=True)
    write(OUT/"receipt.json",dict(code=sha_file(__file__),issue=sha_file(ROOT/"issue.json"),rows=len(q),
          rank=RANK,no_target_in_fit=True,new_denoises=0,
          products={p.name:sha_file(p) for p in OUT.iterdir() if p.name!="receipt.json"}))


if __name__=="__main__":
    main()
