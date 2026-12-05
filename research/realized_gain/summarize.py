import h5py
import numpy as np
import pandas as pd
import torch
from research.reset_innovation.common import tape_file,RAW,field,layout
from .common import OUT,CACHE,rows,receipt,write_json,fingerprint
PHASE={"all":(1,30),"warm":(2,30),"cold":(1,1),"early":(2,5),"middle":(6,15),"late":(16,30)}
MET=["mse","A","Q","A_online","Q_online"]

def source_audit():
    counts=0;leads=[]
    for role in ["fit","val"]:
        table=pd.read_csv(OUT/f"source-{role}.csv.gz")
        for file,d in table.groupby("file"):
            ar=np.load(CACHE/"source"/role/(file+".npy"),mmap_mode="r")
            target=torch.load(tape_file(role,file),map_location="cpu")["w"][1:].numpy()
            for j,r in enumerate(d.itertuples()):
                assert receipt(ar[j])==r.issue and fingerprint(torch.from_numpy(target[j]))==r.reveal
                e=target[j].astype(float)-ar[j].astype(float)
                field=e.reshape(3,-1);cross=field@field.T/field.shape[1]
                assert np.max(abs(cross.diagonal()-[r.base,r.p1,r.p2]))<1e-9
                assert abs(cross[1,2]-(r.base-(r.a1+r.a2)/2+r.q12))<1e-12
                vals=(e**2).mean((-2,-1)).reshape(-1)
                ix=pd.MultiIndex.from_product([["P0","P1","P2"],["u","v"],range(1,21)],names=["arm","channel","lead"])
                leads.append(pd.DataFrame(dict(mse=vals),index=ix).reset_index().assign(file=file,role=role,window=j+1))
                counts+=1
    pd.concat(leads).to_csv(OUT/"source-leads.csv.gz",index=False,float_format="%.10g")
    return counts

def predictability():
    stats=[]
    tr=pd.read_csv(OUT/"source-fit.csv.gz");base={}
    for k in [1,2]:
        g=tr[tr.window>=3].assign(y=lambda d:d[f"a{k}"]-d[f"q{k}{k}"])
        base[k]=g.groupby("file").y.mean().mean()
    for role in ["fit","val","dev","test"]:
        if role in ("fit","val"):
            probs=pd.read_csv(OUT/f"forward-{role}.csv.gz")
            m=pd.read_csv(OUT/f"source-{role}.csv.gz")
        else:
            probs=pd.read_csv(OUT/f"weights-loss-{role}.csv.gz")
            m=pd.read_csv(OUT/f"moments-{role}.csv.gz")
        for k in (1,2):
            gain=m[f"a{k}"]-m[f"q{k}{k}"]
            m[f"last_gain{k}"]=gain.groupby(m.file).shift()
        d=probs.dropna(subset=["pred_gain1"]).merge(m,on=["file","window"],suffixes=("","_truth"))
        for (arm,file),g in d[d.window>=3].groupby(["arm","file"]):
            for k in [1,2]:
                y=g[f"a{k}"]-g[f"q{k}{k}"];p=g[f"pred_gain{k}"]
                signed=y>0;guess=p>0
                stats.append(dict(role=role,arm=arm,file=file,re=g.re.iloc[0],expert=k,
                    sign_hit=(signed==guess).mean(),constant_sign_hit=(signed==(base[k]>0)).mean(),
                    true_positive=guess[signed].mean(),true_negative=(~guess[~signed]).mean(),
                    always_positive_hit=signed.mean(),last_gain_hit=(signed==(g[f"last_gain{k}"]>0)).mean(),
                    last_gain_mse=((g[f"last_gain{k}"]-y)**2).mean(),
                    mean_gain=y.mean(),predicted=p.mean(),amplitude_mse=((p-y)**2).mean(),
                    constant_mse=((base[k]-y)**2).mean(),rank_correlation=y.rank().corr(p.rank())))
    pd.DataFrame(stats).to_csv(OUT/"predictability.csv",index=False)

def main():
    source_count=source_audit();predictability()
    parts=[];leads=[];harms=[];nreceipts=0;leadrows=0
    for role in ("dev","test"):
        for tag in [role,role+"-classic"]:
            tickets=pd.read_csv(OUT/f"receipts-{tag}.csv.gz").set_index(["file","window"])
            for row in rows(role):
                file=row["file"];meta=dict(role=role,file=file,re=row["re"])
                ar=np.load(CACHE/"issued"/tag/(file+".npy"),mmap_mode="r")
                start,n=layout(role,row)
                with h5py.File(RAW/file) as src:
                    truth=[field(src,start+20*j) for j in range(1,n+1)]
                recomputed=[]
                for j,arr in enumerate(ar,1):
                    t=tickets.loc[(file,j)]
                    assert receipt(arr)==t.published and fingerprint(truth[j-1])==t.reveal
                    error=truth[j-1].numpy().astype(float)-arr
                    recomputed.append(np.einsum("mcthw,mcthw->mct",error,error)/(32*64))
                    nreceipts+=1
                f=pd.read_csv(OUT/"raw"/tag/(file+"-lead.csv.gz"))
                d=pd.read_csv(OUT/"raw"/tag/(file+"-component.csv.gz"))
                np.testing.assert_allclose(f.mse,np.array(recomputed).reshape(-1),rtol=1e-9,atol=1e-14)
                for ref,A,Q in [("P0","A","Q"),("P1","A_online","Q_online")]:
                    z=d.merge(d[d.arm==ref][["window","channel","component","mse"]],on=["window","channel","component"])
                    assert (z.mse_y-z.mse_x-z[A]+z[Q]).abs().max()<2e-12
                keys=["window","arm","channel"]
                x=f.groupby(keys).mse.mean();y=d[d.component=="total"].set_index(keys).mse
                assert np.allclose(x,y.sort_index(),rtol=2e-9,atol=1e-13)
                # Reconcile the three experts independently to the parent release.
                from research.solver_features.core import OUT as PRIOR
                old=pd.read_csv(PRIOR/"raw"/"dipred"/role/(file+"-component.csv.gz"))
                old=old[old.arm.isin(["base_full","full3","direct_free"])].replace(
                    {"arm":{"base_full":"P0","full3":"P1","direct_free":"P2"}})
                c=d.merge(old,on=keys+["component"]);assert len(c)==len(old) and (c.mse_x-c.mse_y).abs().max()<1e-12
                if tag!=role:
                    f=f.query("arm=='boa_classic'");d=d.query("arm=='boa_classic'")
                leadrows+=len(f)
                leads.append(f.groupby(["arm","channel","lead"],as_index=False).mse.mean().assign(**meta))
                for phase,(lo,hi) in PHASE.items():
                    v=d[d.window.between(lo,hi)].groupby(["arm","channel","component"],as_index=False)[MET].mean()
                    parts.append(v.assign(phase=phase,**meta))
        weights=pd.read_csv(OUT/f"weights-loss-{role}.csv.gz")
        classic=pd.read_csv(OUT/f"weights-loss-{role}-classic.csv.gz").query("arm=='boa_classic'")
        weights=pd.concat([weights,classic])
        for file,g in weights.groupby("file"):
            z=g.pivot(index="window",columns="arm",values="mse")
            for ref in ("P0","P1"):
                for arm,l in z.items():
                    diff=l-z[ref];cum=diff.cumsum()
                    stable=[j+1 for j in range(1,len(cum)) if (cum.iloc[j:]<0).all()]
                    harms.append(dict(role=role,file=file,re=g.re.iloc[0],arm=arm,ref=ref,
                        harm_windows=int((diff>1e-14).sum()),positive_harm_sum=diff.clip(lower=0).sum(),
                        cumulative_excess=diff.sum(),peak_cumulative_excess=max(0,cum.max()),
                        first_sustained_cumulative_win=stable[0] if stable else None))
    pd.DataFrame(harms).to_csv(OUT/"harm.csv",index=False)
    d=pd.concat(parts);d.to_csv(OUT/"files.csv.gz",index=False)
    d.groupby(["role","phase","re","arm","channel","component"])[MET].mean().to_csv(OUT/"conditions.csv.gz")
    pd.concat(leads).groupby(["role","arm","channel","lead"]).mse.mean().to_csv(OUT/"leads.csv")
    f=d.query("component=='total'").groupby(["role","phase","file","arm"],as_index=False).mse.mean()
    pairs=[]
    for (role,phase),g in f.groupby(["role","phase"]):
        mat=g.pivot(index="file",columns="arm",values="mse")
        ix=np.random.default_rng(2419).integers(0,len(mat),(5000,len(mat)))
        for arm,x in mat.items():
            for ref in ["P0","P1","P2","fixed","scale","boa","boa_classic","stack","flow","history","both_no_feedback"]:
                y=mat[ref];pc=100*(1-x.values[ix].mean(1)/y.values[ix].mean(1))
                lo,hi=np.quantile(pc,[.025,.975])
                pairs.append(dict(role=role,phase=phase,arm=arm,ref=ref,mse=x.mean(),reference=y.mean(),
                    gain=100*(1-x.mean()/y.mean()),lo=lo,hi=hi,wins=int((x<y).sum())))
    p=pd.DataFrame(pairs);p.to_csv(OUT/"paired.csv.gz",index=False)
    outcome=dict(source_receipts=source_count,outer_main_and_classic_receipts=nreceipts,lead_rows=leadrows,
        trajectories=24,all_three_expert_losses_reconciled=True)
    write_json(OUT/"audit.json",outcome);print(outcome)
    print(p.query("phase=='all' and ref=='P1'").pivot(index="arm",columns="role",values="mse").mul(1e6).round(3).to_string())

if __name__=="__main__":main()
