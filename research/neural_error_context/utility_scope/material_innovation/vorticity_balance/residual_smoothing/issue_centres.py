"""Archive already frozen mean corrections without opening development targets."""
import argparse
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

import pandas as pd
import torch

from acquire import fingerprint,save
from acquire_poitiers import CACHE,sha_file,write
from condition_issue import directions,native_defaults
from issue_history_response import PureHistory,RECEIPT as MEASURED_RESPONSE,load_responses
from issue_prospective_band import ISSUE as NUMERIC,paths as numeric_paths,validate_issue
from learn_response import design
from matched_modality import ISSUE as MEASURED,paths,validate
from point_decompose import OUT as POINT,score_at
from mean_control import OUT as HISTORY_MEAN
from ridge_data import FOLDS,fold_arrays
from run_innovations import read_json
from train_prefix import configure

ROOT=Path(__file__).resolve().parent
LOCK=ROOT/"definition.json"
OUTPUT=ROOT/"issue.json"
CHOICES=("measured","numerical")


def observed(domain):
    if domain=="measured":
        src,_=paths()
        validate(src)
    elif domain=="numerical":
        src,_=numeric_paths()
        validate_issue(src)
    else:
        raise ValueError(domain)
    cover=torch.load(src,map_location="cpu",weights_only=False)
    if domain=="numerical":
        cover["pred"]=cover.pop("predictions")
    assert len(cover["rows"])==len(cover["x"])==64
    return cover,src


def identity():
    return dict(code=sha_file(__file__),protocol=sha_file(ROOT/"PROTOCOL.md"),measured=sha_file(MEASURED),
                numerical=sha_file(NUMERIC),measured_response=sha_file(MEASURED_RESPONSE),
                mean=sha_file(POINT/"receipt.json"),history_mean=sha_file(HISTORY_MEAN/"receipt.json"),
                mean_seed=42,folds=[list(x) for x in FOLDS],new_target_reads=0)


def destination(domain):
    return CACHE/f"fixed-mean-{domain}-{sha_file(LOCK)[:20]}.pt"


@torch.no_grad()
def means(p, h, v, u, d, fold, helper):
    q=SimpleNamespace(observed=p[0],native=p[1],anchor=h,upstream=u,strict=v,rows=p[2])
    raw=dict(upstream_difference=u-h,proxy_difference=v-h,native_point=p[1]-h,native_tangent=d[1],
             mistimed_tangent=d[1].roll(4,dims=2),history_secant=d[0],upstream_secant=d[1])
    arms=design(q,raw,helper)
    forecasts=[]
    for arm,key,root in (("point_mean","point_response",POINT),("history_mean","zero_native",HISTORY_MEAN)):
        folder=root/f"{fold}_42_{arm}"
        proof=read_json(root/"receipt.json")
        assert proof["fits"][folder.name]==sha_file(folder/"receipt.json")
        update=score_at(*arms[key],folder,"point_mean",320)
        assert torch.equal(update,update[:,:,:1].expand_as(update))
        forecasts.append(update[:,:,:1])
    return forecasts


@torch.no_grad()
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--smoke",action="store_true")
    args=p.parse_args()
    configure()
    native_defaults()
    torch.set_num_threads(4)
    proof=identity()
    if LOCK.exists():
        assert read_json(LOCK)==proof
    else:
        write(LOCK,proof)
    called=0
    results={}
    diagnostics=[]
    common=load_responses()
    for domain in CHOICES:
        batch,src=observed(domain)
        rows=batch["rows"]
        if domain=="measured":
            assert common["rows"]==rows
        output={}
        for fold,group in enumerate(FOLDS if not args.smoke else FOLDS[:1]):
            _,ids=fold_arrays(rows,group)
            model=PureHistory(fold)
            for rate in (1,2):
                chosen=[i for i in ids if rows[i]["rate"]==rate]
                blocks=[chosen[:1]] if args.smoke else [chosen[j:j+4] for j in range(0,len(chosen),4)]
                for i in blocks:
                    x=batch["x"][i].cuda().contiguous()
                    b=batch["shared"]["native"][i].cuda()
                    u=batch["shared"]["strong_state_history"][i].cuda()
                    v=torch.stack([m["strict_full"][i] for m in batch["pred"].values()]).mean(0).cuda()
                    a=model.point(x,u,v,rate)
                    now=perf_counter()
                    if domain=="measured":
                        d=torch.stack([common[k][i].cuda() for k in ("strong_history","upstream_history")])
                    else:
                        d=model.secant(x,rate,directions(x,model.path.helper)["aligned"])
                        called+=2*len(i)
                    mn,hist=means((x,b,[rows[k] for k in i]),a,v,u,d,fold,model.path.helper)
                    torch.cuda.synchronize()
                    elapsed=1000*(perf_counter()-now)
                    diagnostics.append(dict(domain=domain,fold=fold,rate=rate,windows=len(i),
                                            history_passes=0 if domain=="measured" else 2*len(i),elapsed_ms=elapsed,
                                            native_denoises=0,mean_delta_m_s=mn.square().mean().sqrt().item(),
                                            history_delta_m_s=hist.square().mean().sqrt().item()))
                    for j,k in enumerate(i):
                        output[k]=(a[j].cpu(),mn[j].cpu(),hist[j].cpu())
            print(domain,"fold",fold,len(output),flush=True)
        if not args.smoke:
            assert set(output)==set(range(64))
            packet={name:torch.stack([output[j][k] for j in range(64)])
                    for k,name in enumerate(("anchor","mean_native","mean_history"))}
            save(dict(packet,rows=rows,observations=[fingerprint(x) for x in batch["x"]]),destination(domain))
            results[domain]=dict(source=sha_file(src),cache=sha_file(destination(domain)),windows=len(output))
    tag="smoke" if args.smoke else "issue"
    tab=ROOT/f"{tag}_centres.csv"
    pd.DataFrame(diagnostics).to_csv(tab,index=False)
    write(ROOT/f"{tag}.json",dict(lock=sha_file(LOCK),profiles=results,history_passes=called,native_denoises=0,
          targets_read=0,table=sha_file(tab)))


def load_centres(domain):
    locked=read_json(OUTPUT)
    cache=destination(domain)
    assert locked["lock"]==sha_file(LOCK) and locked["targets_read"]==0
    assert sha_file(cache)==locked["profiles"][domain]["cache"]
    return torch.load(cache,map_location="cpu",weights_only=False)


if __name__=="__main__":
    main()
