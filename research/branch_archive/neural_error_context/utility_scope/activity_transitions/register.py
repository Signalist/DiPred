"""Freeze matched activity origins without reading their verification fields."""

import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F

from error_transfer.data import RAW
from kinematics_data import digest
from state_data import OUT as MEASURED
from well_reserve import WELL


HERE = Path(__file__).resolve().parent
REG = HERE/"registered"
EXPANDED = HERE.parent/"reverse_observer/expanded_ledger.json"
SOURCE = MEASURED/"cache.json"
OLDER = HERE.parent/"revision_risk/records"
ACTIVITY_FLOOR = 1e-12
ACTIVITY_GAP = float(np.log(1.6))
CLOCK_GAP = float(np.log(1.005))
STRIDE = 4


def content(value):
    a = value.numpy() if torch.is_tensor(value) else value
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def cases():
    """Metadata paths from two already-used, non-overlapping populations."""
    measured = json.loads(SOURCE.read_text())["splits"]
    for split,role in (("fit","fit"),("source_selection","development")):
        used = defaultdict(set)
        for r in measured[split]["rows"]:
            used[r["file"]].add(r["origin"])
        old = pd.read_csv(OLDER/f"{split}_inventory.csv")
        for r in old.itertuples(index=False):
            used[r.file].add(r.origin)
        for name,prior in sorted(used.items()):
            yield dict(domain="source",phase=role,role=split,file=name,member=0,prior=sorted(prior),path=RAW/name)
    for r in json.loads(EXPANDED.read_text())["record"]:
        if r["excluded"] or r["group"]!="rayleigh_benard" or r["split"] not in ("train","valid"):
            continue
        role = "fit" if r["split"]=="train" else "development"
        yield dict(r,domain=r["group"],phase=role,role=r["split"],prior=r["origins"],
                   path=WELL.parent/r["group"]/"data"/r["split"]/r["file"])


def clock(file,case):
    if case["domain"]=="source":
        times = np.asarray(file["t"],dtype=np.float64).reshape(-1)
        assert file["u"].shape==file["v"].shape and file["u"].shape==(len(times),64,128)
    else:
        assert case["path"].stat().st_size==case["size"]
        assert list(file["t1_fields/velocity"].shape)==case["shape"]
        coordinates = [file["dimensions/"+key][...] for key in ("x","y","time")]
        assert [content(a) for a in coordinates]==case["coord_hash"]
        times = coordinates[-1].astype(np.float64)
        assert abs(np.median(np.diff(times))-case["dt"])<1e-8
    assert np.all(np.diff(times)>0)
    return times


def velocity(file,case,start,stop):
    if case["domain"]=="source":
        values = np.stack([file[k][start:stop,::2,::2] for k in ("u","v")],axis=1)
        return torch.as_tensor(values,dtype=torch.float32)
    fields = torch.as_tensor(file["t1_fields/velocity"][case["member"],start:stop],dtype=torch.float32)
    return F.avg_pool2d(fields.permute(0,3,2,1).contiguous(),(4,8))


def candidates(case):
    with h5py.File(case["path"],"r") as src:
        time = clock(src,case)
        starts = set(range(0,len(time)-39,STRIDE))-set(case["prior"])
        assert starts
        # Read the union of legal observation prefixes. The final verification tail stays unopened here.
        stop = max(starts)+20
        x = torch.cat([velocity(src,case,a,min(stop,a+24)) for a in range(0,stop,24)])
    assert x.shape==(stop,2,32,64) and x.isfinite().all()
    m = x.diff(dim=0).double().square().mean((1,2,3)).numpy()/np.diff(time[:stop])**2
    rows = []
    for origin in sorted(starts):
        early = float(m[origin:origin+8].mean())
        late = float(m[origin+11:origin+19].mean())
        signed = float(np.log((late+ACTIVITY_FLOOR)/(early+ACTIVITY_FLOOR)))
        rows.append(dict(**{k:case[k] for k in ("domain","phase","role","file","member")},
                         origin=origin,early=early,late=late,signed_change=signed,change=abs(signed),rate=1,
                         dt=float(np.median(np.diff(time[origin:origin+20]))),
                         observed_at=float(time[origin+19]),first_target_at=float(time[origin+20]),
                         last_target_at=float(time[origin+39])))
    return rows


def thresholds(raw):
    out = {}
    for domain,group in raw[raw.phase.eq("fit")].groupby("domain"):
        g = group.sort_values(["change","file","member","origin"])
        weights = 1.0/g.groupby("file").file.transform("size")
        cdf = weights.cumsum().to_numpy()/weights.sum()
        out[domain] = {label:float(g.change.iloc[cdf.searchsorted(q)]) for label,q in (("stable",.5),("transition",.75))}
    return out


def matched(group,limits):
    high = group[group.change.ge(limits["transition"])].sort_values(["change","origin"],ascending=[False,True])
    low = group[group.change.le(limits["stable"])]
    for a in high.itertuples(index=False):
        gap = (np.log(low.late+ACTIVITY_FLOOR)-np.log(a.late+ACTIVITY_FLOOR)).abs()
        keep = (low.origin-a.origin).abs().ge(40) & gap.le(ACTIVITY_GAP)
        keep &= (np.log(low.dt/a.dt)).abs().le(CLOCK_GAP)
        if keep.any():
            valid = low.loc[keep].assign(late_gap=gap.loc[keep])
            b = valid.sort_values(["late_gap","origin"]).iloc[0].to_dict()
            b["origin"] = int(b["origin"])
            return dict(a._asdict(),stratum="transition",late_gap=b["late_gap"]),dict(b,stratum="stable")
    return None


def register(args):
    torch.set_num_threads(4)
    indexed = {}
    for case in cases():
        key = tuple(case[k] for k in ("phase","domain","file","member"))
        assert key not in indexed
        indexed[key] = case
    args.output.mkdir(parents=True,exist_ok=True)
    candidate_path = args.output/"candidates.csv.gz"
    stamp_path = args.output/"candidates.json"
    stamp = dict(code=digest(Path(__file__)),measured=digest(SOURCE),expanded=digest(EXPANDED),
                 earlier_measured={k:digest(OLDER/f"{k}_inventory.csv") for k in ("fit","source_selection")})
    if candidate_path.is_file() and stamp_path.is_file():
        existing = json.loads(stamp_path.read_text())
        assert existing==dict(stamp,candidates=digest(candidate_path))
        raw = pd.read_csv(candidate_path,float_precision="round_trip")
    else:
        observed = []
        for n,case in enumerate(indexed.values(),1):
            observed.extend(candidates(case))
            if n%20==0:
                print("Read",n,"members' candidate observations.",flush=True)
        raw = pd.DataFrame(observed)
        raw.to_csv(candidate_path,index=False)
        stamp_path.write_text(json.dumps(dict(stamp,candidates=digest(candidate_path)),indent=2)+"\n")
    cuts = thresholds(raw)
    accept,cover = [],[]
    for key,group in raw.groupby(["phase","domain","file","member"],sort=True):
        domain = key[1]
        pair = matched(group,cuts[domain])
        cover.append(dict(zip(("phase","domain","file","member"),key),candidates=len(group),
                          high=int(group.change.ge(cuts[domain]["transition"]).sum()),
                          stable=int(group.change.le(cuts[domain]["stable"]).sum()),paired=pair is not None))
        if pair is None:
            continue
        case = indexed[key]
        with h5py.File(case["path"],"r") as f:
            for row in pair:
                origin = int(row["origin"])
                value = velocity(f,case,origin,origin+20).transpose(0,1).contiguous()
                assert value.shape==(2,20,32,64)
                accept.append(dict(row,history_sha=content(value),pair=len(accept)//2))
    g = pd.DataFrame(accept)
    assert not g.duplicated(["domain","file","member","origin"]).any()
    fit,dev = (g[g.phase.eq(k)] for k in ("fit","development"))
    assert set(zip(fit.domain,fit.file)).isdisjoint(zip(dev.domain,dev.file))
    assert set(fit.history_sha).isdisjoint(dev.history_sha)
    for _,s in g.groupby("pair"):
        assert len(s)==2 and s.origin.max()-s.origin.min()>=40
        assert set(s.stratum)=={"transition","stable"}
    pd.DataFrame(cover).to_csv(args.output/"coverage.csv",index=False)
    g.to_csv(args.output/"origins.csv",index=False)
    record = dict(
        code=digest(Path(__file__)),measured_manifest=digest(SOURCE),expanded_ledger=digest(EXPANDED),
        thresholds=cuts,original_members=len(cover),candidate_prefixes=len(raw),windows=len(g),
        pairs=len(g)//2,future_velocities_read_for_registration=False,forecasts_read_for_registration=False,
        confirmed_original_files_opened=0,origins=digest(args.output/"origins.csv"),
    )
    (args.output/"receipt.json").write_text(json.dumps(record,indent=2)+"\n")
    print(pd.DataFrame(cover).groupby(["phase","domain"]).paired.agg(["sum","size"]).to_string(),flush=True)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output",type=Path,default=REG)
    register(p.parse_args())
