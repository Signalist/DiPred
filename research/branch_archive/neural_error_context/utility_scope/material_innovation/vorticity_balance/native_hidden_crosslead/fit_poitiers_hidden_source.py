"""Fit the reserved source-only fold used by published Poitiers comparisons."""

from pathlib import Path

import pandas as pd
import torch

from acquire import CACHE
from acquire_poitiers import sha_file,write
from crosslead_hidden import fields_for,indexed_fields,model_inputs,normalize
from fit_band_state import STEPS
from fit_hidden import load,prediction,train
from fit_horizon_state import open_cache,save_receipt
from fit_measured_scope import SEEDS,with_columns
from fit_medium_transfer import measured_panel,records
from fit_signed_state import inputs
from hidden_cache import Capture,HiddenArchive,RECORD,tensor_keys
from initial_inputs import KEYS,fields,fold,sources
from replay_poitiers import FOLD
from replicate_middle_direct import draws
from run_innovations import read_json
from score_external import GZIP

ROOT=Path(__file__).resolve().parent
OUT=ROOT/"external_source"
ARMS=("hidden_aligned","clean_fields","hidden_parallel")


@torch.inference_mode()
def supplement(archive, panels):
    expected={}
    for p in panels:
        x=p.data["x"].cpu()
        for k,a,b in zip(tensor_keys(x),x,p.data["refs"]["native"].cpu()):
            if k not in archive.index and k not in expected:
                expected[k]=(a.clone(),b.clone())
    label=OUT/"captured.json"
    archive_id=sha_file(RECORD/"receipt.json")
    if label.exists():
        note=read_json(label)
        f=CACHE/note["cache"]
        assert note["source_features"]==archive_id and sha_file(f)==note["sha256"]
        extra=torch.load(f,map_location="cpu",weights_only=True)
        assert list(extra)==list(expected)
        return extra
    net=Capture()
    keys=list(expected)
    extra={}
    rows=[]
    for j in range(0,len(keys),16):
        sample=keys[j:j+16]
        x,b=(torch.stack(part).cuda() for part in zip(*(expected[k] for k in sample)))
        ref,clean,hid=net(x)
        diff=(ref-b).square().mean((1,2,3,4)).sqrt().cpu()
        assert diff.max()<2e-4,diff.max()
        for k,c,h,v in zip(sample,clean.cpu().half(),hid.cpu().half(),diff.tolist()):
            extra[k]=(c,h)
            rows.append(dict(observed_sha256=k,rms_m_s=v))
    file=CACHE/("dipred-poitiers-source-"+archive_id[:20]+".pt")
    tmp=file.with_suffix(".partial")
    torch.save(extra,tmp)
    tmp.replace(file)
    pd.DataFrame(rows).to_csv(OUT/"parity.csv",index=False)
    write(label,dict(cache=file.name,sha256=sha_file(file),source_features=archive_id,
                     windows=len(keys),new_native_denoises=4*len(keys),labels_stored=False))
    print("additional pre-existing source windows",len(keys),flush=True)
    return extra


def packed(p, archive, extra):
    x=p.data["x"]
    items=[]
    for key in tensor_keys(x):
        i=archive.index.get(key)
        items.append(extra[key] if i is None else (archive.clean[i],archive.hidden[i]))
    packet=tuple(torch.stack(column).to(x) for column in zip(*items))
    return fields_for(p,packet)


def run():
    torch.backends.cuda.matmul.allow_tf32=False
    OUT.mkdir(exist_ok=True)
    h=HiddenArchive()
    p,groups,middle,identity=sources()
    bank=fields((*p.values(),middle))
    a,b,source,panel,legal,ix,scope=fold(p,groups[FOLD],middle,FOLD)
    frozen=open_cache()["folds"][FOLD]
    assert frozen["train_rows"]==source["rows"][KEYS].to_dict("records")
    d,w,z,u=(frozen[k].cuda() for k in ("primary_train","primary_outer","seed_train","seed_outer"))
    training=measured_panel(source,bank,d,z,frozen["train_rows"])
    hold=measured_panel(legal,bank,w,u,frozen["outer_rows"],inputs(panel,ix),scope)
    more=supplement(h,(training,hold))
    raw=packed(training,h,more)
    test=packed(hold,h,more)
    norms=normalize(indexed_fields(raw))
    train_inputs=model_inputs(raw,norms)
    test_inputs=model_inputs(test,norms)
    base=training.base()
    truth=training.data["y"]
    for seed in SEEDS:
        out=OUT/str(seed)
        out.mkdir(exist_ok=True)
        proof=out/"definition.json"
        settings=dict(code=sha_file(__file__),archive=sha_file(RECORD/"receipt.json"),extra=sha_file(OUT/"captured.json"),
                      source=identity,seed=seed,fold=FOLD,arms=list(ARMS),prior_schedule="seed then seed+101",
                      poitiers_targets_used=False)
        if not proof.exists():
            write(proof,settings)
        assert read_json(proof)==settings
        order=draws(a,b,FOLD,seed)+draws(a,b,FOLD,seed+101)
        assert len(order)==960
        scale=out/"scales.pt"
        torch.save(tuple(tuple(v.cpu() for v in q) for q in norms),scale)
        rows,fits=[],{}
        for arm in ARMS:
            path=out/arm
            path.mkdir(exist_ok=True)
            train(path,arm,train_inputs[arm],base,truth,order,seed,sha_file(proof),[(hold,test_inputs)],False)
            fits[arm]=sha_file(path/"receipt.json")
            for step in STEPS:
                d,_,_=prediction(load(path,step),test_inputs[arm],arm)
                assert not d[:,:,0].any()
                records(rows,hold,FOLD,arm,step,seed,hold.base().cpu()+d)
            print("frozen external source head",seed,arm,flush=True)
        score=with_columns(pd.DataFrame(rows))
        score.to_csv(out/"physical_leads.csv.gz",index=False,compression=GZIP)
        save_receipt(out,"receipt.json",definition=sha_file(proof),fits=fits,updates=len(fits)*960,
                     scales=sha_file(scale),new_confirmation_opened=0,new_native_denoises=0)


if __name__=="__main__":
    run()
