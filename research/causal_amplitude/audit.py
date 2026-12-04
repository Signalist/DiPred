"""Check raw provenance and archive receipts. Aggregate with complete trajectories as units."""
import hashlib
import json
from pathlib import Path
import h5py
import numpy as np
import pandas as pd
from research.reset_innovation.common import RAW, ROOT, PRIOR, rows, layout, digest, write_json
from .source import OUT, OLD, CACHE, CONFIG, folds

def manifest():
    result=[]
    res={}
    for role in ("fit","val","dev","test"):
        groups=set()
        for row in rows(role):
            name=row["file"]
            with h5py.File(RAW/name) as f:
                dt=np.diff(f["t"][:].flatten())
                assert np.max(abs(dt-.02))<4e-6 and f["u"].shape==f["v"].shape
                assert f["u"].shape[1:]==(64,128) and f["re"][()]==row["re"]
                start,n=layout(role,row)
                result.append(dict(role=role,file=name,re=row["re"],aoa=row["aoa"],frames=len(f["u"]),
                    dt_min=dt.min(),dt_max=dt.max(),native_grid="64x128",model_grid="32x64",
                    start=start,windows=n,fold=folds().get(name,-1),sha256_first200=row["sha256_first200"],
                    source_file_sha256=digest(RAW/name)))
                groups.add(row["re"])
        res[role]=groups
    assert sum(map(len,res.values()))==len(set.union(*res.values()))
    pd.DataFrame(result).to_csv(OUT/"data.csv",index=False)
    assert len({r["sha256_first200"] for r in result})==81
    kit=RAW.parents[2]/"realpde_t2_starting_kit_v6"/"example_data"
    extra=sorted(p.name for p in RAW.glob("*.h5") if p.name not in {r["file"] for r in result})
    evidence=dict(source=CONFIG["source"],manifest=digest(ROOT/"metadata/manifest.json"),
        backbone_provenance=digest(PRIOR/"sources.json"),source_weights=digest(OLD/"lock.json"),
        extra_train_real=extra,outer_Re={k:sorted(v) for k,v in res.items()},
        physical_units="Native stored velocity units; no SI unit attributes in the supplied HDF5.",
        excluded_example_generator=str(kit/"make_example.py"),example_proof=digest(kit/"make_example.py"),
        excluded_examples=[p.name for p in sorted((kit/"test_real").glob("*.h5"))],
        missing_external="Accessible project .h5 inventory; no independent comparable measured cohort verified. Some unrelated project subdirectories inaccessible.")
    write_json(OUT/"provenance.json",evidence)
    print("data manifest",len(result),"unique files;",len(set.union(*res.values())),"disjoint Re",flush=True)

def summaries():
    files=[];details=[];receipts=0;total=0
    for folder in sorted((OUT/"frames").glob("*/*")):
        back=folder.parent.name;role=folder.name
        tickets=pd.read_csv(OUT/f"issues-{role}-{back}.csv.gz").set_index(["file","window"])
        assert len(list(folder.glob("*.npz")))==len(rows(role))
        for path in sorted(folder.glob("*.npz")):
            f=path.stem
            with np.load(path) as a:
                ar=a["arms"].tolist();metrics=a["metrics"].tolist();re=float(a["re"]);v=a["values"]
            archive=np.load(CACHE/"issued"/role/back/(f+".npy"),mmap_mode="r")
            assert len(archive)==len(v)
            for j,values in enumerate(archive):
                tok=tickets.loc[(f,j+1)]
                assert hashlib.sha256(values).hexdigest()==tok.new_issue
                receipts+=1
            assert np.max(abs(v[:,ar.index("base_full"):ar.index("base_full")+1,:,:,0]-v[...,0]-
                              (v[...,4]-v[...,5])))<1e-12
            assert np.allclose(v[...,0].mean(3),(v[...,1]+v[...,2]).mean(3))
            total+=int(np.prod(v.shape[:-1]))
            v=np.concatenate([v,v[:,[ar.index("old_joint_"+str(s)) for s in (42,7,109)]].mean(1,keepdims=True)],1)
            ar.append("old_joint")
            for phase,part in [("all",v),("cold",v[:1]),("early",v[1:5]),("middle",v[5:15]),("late",v[15:]),("warm",v[1:])]:
                for name,z in zip(ar,part.mean((0,2,3))):
                    files.append(dict(back=back,role=role,file=f,re=re,arm=name,phase=phase,**dict(zip(metrics,z))))
            for j,name in enumerate(ar):
                for ch in range(2):
                    for lead,z in enumerate(v[1:,j,ch].mean(0),1):
                        details.append(dict(back=back,role=role,file=f,re=re,arm=name,channel="uv"[ch],
                            lead=lead,**dict(zip(metrics,z))))
    d=pd.DataFrame(files)
    d.to_csv(OUT/"files.csv.gz",index=False)
    d.groupby(["back","role","phase","arm"])[metrics].mean().to_csv(OUT/"matrix.csv")
    d.query("phase=='warm'").groupby(["back","role","re","arm"])[metrics].mean().to_csv(OUT/"by-re.csv")
    pd.DataFrame(details).groupby(["back","role","arm","channel","lead"])[metrics].mean().to_csv(OUT/"leads.csv")
    # Reconcile repeated references with the previous run's micro/frame table.
    prior=pd.read_csv(OLD/"matrix.csv")
    paired=[]
    for (back,role),cohort in d.query("phase=='warm'").groupby(["back","role"]):
        mat=cohort.pivot(index="file",columns="arm",values="mse")
        common=set(prior.arm)&set(mat.columns)
        for name in common:
            ref=prior.query("back==@back and role==@role and arm==@name").mse
            assert abs(float(ref.iloc[0])-mat[name].mean())<1e-10
        draws=np.random.default_rng(2419).integers(0,len(mat),(5000,len(mat)))
        for name,av in mat.items():
            for ref in ["raw","base_none","base_full","old_joint","fixed","amp","direct_equal","direct_free","full3","g0","g0_offset"]:
                if ref not in mat:continue
                x=av.to_numpy();y=mat[ref].to_numpy()
                delta=100*(1-x[draws].mean(1)/y[draws].mean(1))
                lo,hi=np.quantile(delta,[.025,.975])
                paired.append(dict(back=back,role=role,arm=name,ref=ref,mse=x.mean(),reference=y.mean(),
                    gain=100*(1-x.mean()/y.mean()),lo=lo,hi=hi,wins=int((x<y).sum()),files=len(x)))
    pd.DataFrame(paired).to_csv(OUT/"paired.csv",index=False)
    result=dict(trajectory_files=len(d.file.unique()),receipts=receipts,lead_channel_model_rows=total,
                reconciled_prior_reference_mse=True,verified_field_receipts=True)
    write_json(OUT/"audit.json",result)
    print(result,flush=True)

if __name__=="__main__":
    import sys
    for job in sys.argv[1:]:
        {"manifest":manifest,"summaries":summaries}[job]()
