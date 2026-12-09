"""Issue a fixed strong validation forecast and source group-held fine references."""

import argparse
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from band_readout import BandReadout, features
from boundary_data import load_fold
from fit_dynamic import setup
from fit_phase import save, trusted
from generator import draw
from matched_training import fit_model
from run_band_fit import BAND, issue_checkpoint, numeric
from run_gradient_probe import CACHE, SOURCE, TRANSFER, archive
from run_numerical_refit import join
from stage_refinement_fields import filestamp

HERE = Path(__file__).resolve().parent
ANCHOR = HERE / "anchors"
SEED = 42
STEPS = 384


def registered_inputs(fold):
    trusted(SOURCE, "files.csv")
    registry = pd.read_csv(SOURCE / "files.csv").set_index("fold")
    record = registry.loc[fold].to_dict()
    num = torch.load(archive(record, "file", "data"), map_location="cpu", weights_only=True)
    num_y = torch.load(archive(record, "targets", "label_sha256"), map_location="cpu", weights_only=True)
    m, note = load_fold(fold)
    previous = trusted(TRANSFER, "registration.csv")
    all_panels = torch.load(archive(previous, "packet_file", "packet_sha256"),map_location="cpu",weights_only=True)
    views = {k.split("/")[1]:{**v, "hidden":v["direct"]} for k,v in all_panels.items() if k.startswith(f"{fold}/")}
    ids = dict(numerical=record["data"], numerical_source_targets=record["label_sha256"],
               measured=note["reference_binding"], numeric_held=previous["packet_sha256"])
    return m, num, num_y, views, ids


def signatures(x,y):
    buffer = torch.cat((x.cpu(),y.cpu()),2).transpose(1,2).contiguous().numpy()
    return [set(hashlib.sha256(z.tobytes()).digest() for z in row) for row in buffer]


def choose(q, idx):
    features_, a, s = q
    return {k:v[idx] for k,v in features_.items()}, a[idx], s[idx]


def reissue_outer(fold, held, numerical):
    stage=BAND/str(SEED)/str(fold)
    receipt=trusted(stage,"mixed_order.csv")
    pack=torch.load(archive(receipt,"issue","issue_sha256"),map_location="cpu",weights_only=True)
    weight=stage/"fine"/"step384.pt"
    issued=issue_checkpoint(weight, "fine", features(held))
    torch.testing.assert_close(issued,pack["measured_original"][384]["fine"],rtol=4e-6,atol=8e-8)
    outer={"measured_original":issued}
    for scope,v in numerical.items():
        outer[scope]=issue_checkpoint(weight,"fine",numeric(v,v["hidden"],fold))
        torch.testing.assert_close(outer[scope],pack[scope][384]["fine"],rtol=4e-6,atol=8e-8)
    return outer,filestamp(weight)


def fit(fold):
    m,n,ny,held,ids=registered_inputs(fold)
    known,y,_=m["fitting"]
    m_count=len(y)
    physical=torch.cat((y,ny)).cuda()
    design=join(features(m["fitting"]),numeric(n,n["hidden"],fold))
    meta=pd.DataFrame([*known["rows"],*n["rows"]])
    groups=meta.group.astype(int).to_numpy()
    medium=np.arange(len(groups))>=m_count
    g_measured=set(groups[~medium])
    assert set(groups[medium]).issubset(g_measured)
    sig=signatures(torch.cat((known["x"],n["x"])),physical)
    issue=torch.full_like(physical.cpu(),torch.nan)
    coverage=np.zeros(len(groups),dtype=int)
    base=ANCHOR/str(fold)
    base.mkdir(exist_ok=True,parents=True)
    counts=[]
    for group in sorted(g_measured):
        val=np.flatnonzero(groups==group)
        forbidden=set.union(*(sig[i] for i in val))
        files_=set(meta.file.iloc[val])
        eligible=(groups!=group)&~meta.file.isin(files_).to_numpy()
        eligible &= np.array([v.isdisjoint(forbidden) for v in sig])
        tr=np.flatnonzero(eligible)
        a=np.flatnonzero(~medium[tr])
        b=np.flatnonzero(medium[tr])
        assert len(a)>.5*m_count and len(b)>.5*len(ny), (fold,group,len(a),len(b))
        draws_m=draw(meta.iloc[tr[a]].reset_index(drop=True),STEPS,SEED)
        draws_n=draw(meta.iloc[tr[b]].reset_index(drop=True),STEPS,SEED)
        ledger=[np.r_[a[i[:2]],b[j[:2]]] for i,j in zip(draws_m,draws_n)]
        folder=base/str(group)
        point,_=fit_model(BandReadout,"fine","aligned",choose(design,tr),choose(design,val),
                          physical[tr],ledger,folder,SEED)
        issue[val]=point[STEPS]
        coverage[val]+=1
        pd.DataFrame(tr[np.asarray(ledger)]).to_csv(folder/"draws.csv",header=False,index=False)
        counts.append(dict(group=int(group),excluded_centers=len(val),allowed=len(tr),
                           fit_measured=len(a),fit_numerical=len(b),weight=filestamp(folder/"step384.pt")))
        print("Group-held fine reference",fold,group,len(val),flush=True)
    assert (coverage==1).all() and torch.isfinite(issue).all()
    reference,weight=reissue_outer(fold,m["held"],held)
    original=torch.cat((known["hidden"],n["hidden"]))
    mse=lambda v:(physical.cpu()-v).square().mean((1,2,3,4)).numpy()
    info=meta[["file","group","boundary","rate"]].assign(medium=np.where(medium,"numerical","measured"),
        lower_mse=mse(original),fine_mse=mse(issue),correction_mse=(issue-original).square().mean((1,2,3,4)).numpy())
    info.to_csv(base/"source.csv",index=False)
    pd.DataFrame(counts).to_csv(base/"jobs.csv",index=False)
    path=CACHE/f"frozen-temporal-anchor-{fold}.pt"
    torch.save(dict(fitting=issue,held=reference),path)
    save(base,code=filestamp(__file__),protocol=filestamp(HERE/"PROTOCOL.md"),source_binding=ids,
         cache=path.name,cache_sha256=filestamp(path),outer_weight=weight,
         updates=len(counts)*STEPS,new_native_denoises=0,new_confirmation_opened=0,
         inner_excluded_complete_frames=True,outer_reissued=True)
    print("Verified frozen fine fold",fold,len(issue),flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--fold",type=int,choices=(0,1,2))
    arg=cli.parse_args()
    setup()
    torch.set_num_threads(4)
    for k in (0,1,2) if arg.fold is None else (arg.fold,):
        fit(k)
