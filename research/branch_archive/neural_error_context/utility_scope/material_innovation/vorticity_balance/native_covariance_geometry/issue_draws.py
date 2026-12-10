"""Sample a small noise ensemble from the unchanged frozen four-step graph."""
from pathlib import Path
from time import perf_counter

import pandas as pd
import torch
import torch.nn.functional as F

from acquire import fingerprint,save
from acquire_poitiers import CACHE,sha_file,write
from condition_issue import CHECKPOINT,Native,STEPS,native_defaults,native_map
from issue_centres import CHOICES,observed
from train_prefix import configure

ROOT=Path(__file__).resolve().parent
SAMPLES=4
SEEDS=(248061,815239)


def selected(rows):
    by={}
    for i,a in enumerate(rows):
        key=(a["file"],a["rate"])
        if key not in by or a["boundary"]<rows[by[key]]["boundary"]:
            by[key]=i
    return [by[k] for k in sorted(by)]


def cache(domain):
    return CACHE/f"native-conditional-draws-v1-{domain}.pt"


@torch.no_grad()
def main():
    configure()
    torch.set_num_threads(4)
    native_defaults()
    model=Native()
    nt=model.net.net
    steps=[]
    h=nt.register_forward_pre_hook(lambda _,a:steps.append(int(a[1][0])))
    r=[]
    s={}
    try:
        for domain in CHOICES:
            a,path=observed(domain)
            todo=selected(a["rows"])
            assert len(todo)==32 and len({a["rows"][i]["file"] for i in todo})==16
            arms=[]
            for repeat,seed in enumerate(SEEDS):
                generator=torch.Generator(device="cuda").manual_seed(seed)
                block=[]
                for j in range(0,len(todo),4):
                    idx=todo[j:j+4]
                    x=a["x"][idx].cuda().contiguous()
                    condition=(x-model.mean)/model.std
                    n=torch.randn((len(x)*SAMPLES,*x.shape[1:]),generator=generator,device=x.device,dtype=x.dtype)
                    z=condition.repeat_interleave(SAMPLES,0)
                    steps.clear()
                    torch.cuda.synchronize()
                    start=perf_counter()
                    b=native_map(model,z,n)
                    torch.cuda.synchronize()
                    latency=(perf_counter()-start)*1000
                    assert tuple(steps)==STEPS and b.isfinite().all()
                    pooled=F.avg_pool2d(b.flatten(1,2),4).reshape(len(x),SAMPLES,2,20,8,16)
                    assert pooled.std(1).mean()>0
                    block.append(pooled.cpu())
                    for i,q in zip(idx,pooled.std(1).flatten(1).mean(1).cpu().tolist()):
                        row=a["rows"][i]
                        r.append(dict(domain=domain,file=row["file"],index=i,rate=row["rate"],boundary=row["boundary"],
                                      repeat=repeat,noise_seed=seed,draws=SAMPLES,denoises=4*SAMPLES,batch_ms=latency,coarse_std=q))
                arms.append(torch.cat(block))
            target=cache(domain)
            save(dict(indices=todo,rows=[a["rows"][i] for i in todo],observations=[fingerprint(a["x"][i]) for i in todo],
                      draws=torch.stack(arms)),target)
            s[domain]=dict(fingerprint=sha_file(target),source=sha_file(path),windows=len(todo))
            print(domain,len(todo),"windows,",len(todo)*len(SEEDS)*SAMPLES*4,"denoises",flush=True)
    finally:
        h.remove()
    table=ROOT/"samples.csv"
    tab=pd.DataFrame(r)
    tab.to_csv(table,index=False)
    write(ROOT/"issue.json",dict(code=sha_file(__file__),protocol=sha_file(ROOT/"PROTOCOL.md"),backbone=sha_file(CHECKPOINT),
          steps=list(STEPS),seeds=list(SEEDS),target_reads=0,per_seed_draws=SAMPLES,sources=s,table=sha_file(table),
          new_denoises=int(tab.denoises.sum())))


if __name__=="__main__":
    main()
