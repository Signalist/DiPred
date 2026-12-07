"""Re-issue the frozen released forecast on the qualified earlier numerical fit archive."""
import argparse
import inspect

import pandas as pd
import torch

from acquire import CACHE, fingerprint, save
from acquire_poitiers import sha_file,write
from build_issue import CACHE as OLD_CACHE, HERE as OLD_ARCHIVE
from cylinder_data import BASE,HISTORY as OLD_HISTORY
from excitation_data import catalog
from fit_native_order import ROOT
from issue_prospective_band import CHECKPOINT,Forecaster,TIMES
from native_components_history import SEEDS
from prepare_density import assert_no_repeated_frames
from probe_repeatability import PANEL_NAMES,load_panels
from register_prospective_band import CAMP,COHORTS,DOMAIN,canon
from replay_coverage_endpoints import replay
from regime_data import CENTER,HISTORY
from run_innovations import read_json
from train_prefix import configure


OUT=ROOT/"older_sources"
LOCK=OUT/"registration.json"
ISSUE=OUT/"issue.json"
TARGET=OUT/"target.json"


def key(frame):
    return frame.file, int(frame.boundary), int(frame.rate)


def cache(label):
    return CACHE / f"dipred-order-older-fit-{sha_file(LOCK)[:18]}-{label}.pt"


def register():
    OUT.mkdir(parents=True,exist_ok=True)
    manifest=OLD_ARCHIVE/"archive.json"
    proof=read_json(manifest)["panels"]["fit"]
    old_rows=ROOT.parent/"forecast"/"windows.csv"
    rows=pd.read_csv(old_rows)
    selected=rows[rows.panel.eq("fit")&rows.domain.eq(DOMAIN)]
    names=set(selected.file.map(canon))
    assert len(names)==proof["files"]==28 and len(selected)==proof["rows"]==224
    novel=set(canon(k) for k in catalog())
    root=CAMP/"reservation.json"
    new=read_json(root)["panels"]
    other={canon(x["file"]) for k,rows_ in new.items() if k!="sim_fit" for x in rows_ if x["domain"]==DOMAIN}
    trained={canon(x["file"]) for x in new["sim_fit"] if x["domain"]==DOMAIN}
    assert names==trained
    reservations={str(root.relative_to(CAMP)):sha_file(root)}
    for file in (COHORTS/"reservation.json",COHORTS/"realpde_remaining_reservation.json"):
        r=read_json(file)
        all_rows=r.get("records",[])+[x for slot in r.get("panels",{}).values() for x in slot]
        other.update(canon(x["file"]) for x in all_rows if x["domain"]==DOMAIN)
        reservations[str(file.relative_to(CAMP))]=sha_file(file)
    assert not names&(other|novel)
    assert selected.groupby("file").size().eq(8).all()
    cfg=dict(code=sha_file(__file__),protocol=sha_file(ROOT/"SOURCE_ARCHIVE_PROTOCOL.md"),archive=sha_file(manifest),
             row_ledger=sha_file(old_rows),allowed_sources=sorted(names),reservations=reservations,windows=len(selected),
             already_used_training_only=True, native_checkpoint=sha_file(CHECKPOINT),steps=TIMES,seeds=list(SEEDS),
             issue=sha_file(inspect.getfile(Forecaster)),replay=sha_file(inspect.getfile(replay)),
             new_confirmation_opened=0,target_values_read=0)
    if LOCK.is_file():
        assert read_json(LOCK)==cfg
    else:
        write(LOCK,cfg)
    lookup={key(x):x for x in selected.itertuples(index=False)}
    assert len(lookup)==len(selected)
    return lookup,proof


@torch.no_grad()
def issue(ledger,proof):
    out=cache("issue")
    if ISSUE.is_file():
        assert read_json(ISSUE)["tensor"]==sha_file(out)
        return
    source=OLD_CACHE/"fit-observed.pt"
    assert sha_file(source)==proof["observed"]
    draft=torch.load(source,map_location="cpu",weights_only=False)
    assert "y" not in draft
    rows=draft["rows"]
    x=draft["x"]
    old=draft["references"]
    native,c=(old[k] for k in ("native",BASE))
    old_h=old[OLD_HISTORY]
    keys=[(r["file"],int(r["boundary"]),int(r["rate"])) for r in rows]
    assert set(keys)==set(ledger) and len(keys)==len(ledger)
    for i,k in enumerate(keys):
        check=ledger[k]
        assert fingerprint(x[i])==check.x_sha and fingerprint(native[i])==check.native_sha
    tool=Forecaster()
    result={k:torch.empty_like(native) for k in (CENTER,HISTORY)}
    audit=[]
    for rate in (1,2):
        ids=[i for i,r in enumerate(rows) if r["rate"]==rate]
        for offset in range(0,len(ids),4):
            j=ids[offset:offset+4]
            h,issued=replay(tool,*(z[j].cuda().contiguous() for z in (x,c,native)),rate)
            assert tool.spatial.engine.steps==[]
            assert torch.allclose(h,old_h[j].cuda(),atol=.002,rtol=0.)
            for name,k in ((CENTER,"full"),(HISTORY,"strict_full")):
                result[name][j]=torch.stack([issued[str(s)][k] for s in SEEDS]).mean(0)
        i=ids[0]
        shared,values=tool(x[i:i+1].cuda().contiguous(),rate)
        assert tool.spatial.engine.steps==TIMES and tool.spatial.engine.reference.denoises==4
        one={"native":shared["native"],CENTER:torch.stack([values[str(s)]["full"] for s in SEEDS]).mean(0),
             HISTORY:torch.stack([values[str(s)]["strict_full"] for s in SEEDS]).mean(0)}
        for name,t in one.items():
            ref=native if name=="native" else result[name]
            err=(t.cpu()-ref[i:i+1]).square().mean().sqrt().item()
            assert err<1e-4,(name,rate,err)
            audit.append(dict(file=rows[i]["file"],rate=rate,arm=name,rms_m_s=err,steps=4 if name=="native" else 0))
        # A fresh checkpoint-free replayer is required for the next rate to track zero new issue calls.
        if rate==1:
            tool=Forecaster()
        print(rate,len(ids),"older training windows replayed",flush=True)
    result["native"]=native
    rows=[dict(r,x_sha256=fingerprint(x[i]),**{k+"_sha256":fingerprint(v[i]) for k,v in result.items()}) for i,r in enumerate(rows)]
    assert all(v.isfinite().all() for v in result.values())
    products=(OUT/"online.csv",OUT/"issued.csv")
    pd.DataFrame(audit).to_csv(products[0],index=False)
    pd.DataFrame(rows).to_csv(products[1],index=False)
    save(dict(rows=rows,x=x,refs=result),out)
    write(ISSUE,dict(registration=sha_file(LOCK),file=out.name,tensor=sha_file(out),source=proof["observed"],
                     new_native_denoises=sum(r["steps"] for r in audit),replay_native_denoises=0,
                     new_confirmation_opened=0,target_values_read=0,products={f.name:sha_file(f) for f in products}))


def labels(ledger,proof):
    receipt=read_json(ISSUE)
    assert receipt["registration"]==sha_file(LOCK) and receipt["target_values_read"]==0
    path=CACHE/receipt["file"]
    assert sha_file(path)==receipt["tensor"]
    dest=cache("target")
    if TARGET.is_file():
        held=read_json(TARGET)
        assert held["issued"]==sha_file(ISSUE) and sha_file(dest)==held["tensor"]
        return
    issue_data=torch.load(path,map_location="cpu",weights_only=False)
    registered=OLD_CACHE/"fit-target.pt"
    assert sha_file(registered)==proof["target"]
    stored=torch.load(registered,map_location="cpu",weights_only=False)
    target=stored["y"]
    for i,(a,b) in enumerate(zip(issue_data["rows"],stored["rows"])):
        k=(a["file"],int(a["boundary"]),int(a["rate"]))
        assert all(a[n]==b[n] for n in ("file","boundary","rate","group")) and fingerprint(target[i])==ledger[k].y_sha
    panels,_,identity=load_panels()
    existing={n:dict(x=p["x"],y=p["y"],rows=p["rows"]) for n,p in zip(PANEL_NAMES,panels)}
    verified=assert_no_repeated_frames(issue_data,target,existing)
    assert len(target)==len(issue_data["rows"])==224
    save(dict(y=target,rows=issue_data["rows"]),dest)
    write(TARGET,dict(issued=sha_file(ISSUE),source=proof["target"],file=dest.name,tensor=sha_file(dest),
                      overlap=verified,existing=identity,windows=len(target),new_confirmation_opened=0))
    print(verified,flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("register","issue","target"))
    opt=parser.parse_args()
    configure()
    registration=register()
    if opt.stage=="issue":
        issue(*registration)
    if opt.stage=="target":
        labels(*registration)
