"""Trajectory-weighted scores, fixed-seed paired intervals and physical-field figures."""
import argparse
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from .train import CFG,OUT

VALUES=["before","mse","direction","energy"]


def grouped(table, keys):
    part=table.copy()
    bad=~np.isfinite(part.mse)
    part["bad"]=bad.astype(int)
    part[VALUES]=part[VALUES].replace([np.inf,-np.inf],np.nan)
    g=part.groupby(keys,sort=False)
    result=g[VALUES].mean()
    invalid=g.bad.sum()>0
    result.loc[invalid,["before","direction","energy"]]=np.nan
    result.loc[invalid,"mse"]=np.inf
    return result.reset_index()


def reductions(path):
    tr=[]; lead=[]; seg=[]
    for data in pd.read_csv(path,chunksize=160000):
        data["rows"]=1
        data["bad"]=(~np.isfinite(data.mse)).astype(int)
        data[VALUES]=data[VALUES].replace([np.inf,-np.inf],np.nan)
        data["block"]=(data.lead-1)//20+1
        base=["arm","seed","channel"]
        for rows,extra in ((tr,["file"]),(lead,["lead"]),(seg,["block","file"])):
            keys=base+extra
            rows.append(data.groupby(keys,sort=False)[VALUES+["rows","bad"]].sum())
    def combine(rows):
        df=pd.concat(rows)
        df=df.groupby(level=list(range(df.index.nlevels))).sum()
        out=df[VALUES].div(df.rows,axis=0)
        out.loc[df.bad>0,["before","direction","energy"]]=np.nan
        out.loc[df.bad>0,"mse"]=np.inf
        return out.reset_index()
    return combine(tr),combine(lead),combine(seg)


def with_geometry(table):
    table["net"]=table.before-table.mse
    denom=2*np.sqrt(table.before*table.energy)
    table["cosine"]=table.direction/denom.where(denom>2e-24)
    table["gain"]=100*table.net/table.before.where(table.before>0)
    return table


def compare(table,mode,role):
    files=grouped(table,["arm","file"]).pivot(index="file",columns="arm",values="mse")
    assert not files.isna().any().any()
    rng=np.random.default_rng(CFG["bootstrap"]["seed"])
    draw=rng.integers(len(files),size=(CFG["bootstrap"]["draws"],len(files)))
    rows=[]
    for arm in files:
        if "/from-" in arm:
            continue
        if mode in ("cross","same"):
            refs={"Native","SimpleRes-physical","Wide-physical","Tangent-physical"}
            if "standard" in arm:
                refs.update({"SimpleRes-standard","Wide-standard",arm.replace("standard","physical")})
            if "/" in arm:
                refs.add(arm.split("/")[0])
            if arm.startswith("Motion"):
                refs.add(arm.replace("Motion","LeadOnly"))
        elif mode=="frame":
            refs={"Native","FrameDirect@closed",arm.replace("@closed","@open")}
        else:
            refs={"Native","closed_SimpleRes-physical@closed","closed_Wide-physical@closed",
                  arm.replace("@closed","@open"),arm.replace("closed_","open_")}
        for ref in sorted(refs.intersection(files.columns)-{arm}):
            a,b=files[arm].to_numpy(),files[ref].to_numpy()
            if not (np.isfinite(a).all() and np.isfinite(b).all()):
                rows.append(dict(role=role,arm=arm,ref=ref,n=len(a),wins=(a<b).sum(),
                                 gain=np.nan,lo=np.nan,hi=np.nan,failed_arm_files=(~np.isfinite(a)).sum(),
                                 failed_ref_files=(~np.isfinite(b)).sum()))
                continue
            gain=100*(1-a.mean()/b.mean())
            interval=100*(1-a[draw].mean(1)/b[draw].mean(1))
            delta=b-a
            high=np.abs(delta).argmax()
            leave=np.arange(len(delta))!=high
            rows.append(dict(role=role,arm=arm,ref=ref,n=len(a),wins=(a<b).sum(),
                       gain=gain,lo=np.quantile(interval,.025),hi=np.quantile(interval,.975),
                       max_abs_fraction=abs(delta[high])/max(np.abs(delta).sum(),1e-30),
                       omit_largest_gain=100*(1-a[leave].mean()/b[leave].mean())))
    return pd.DataFrame(rows)


def run(mode):
    folder=OUT/mode
    roles={"cross":["fit","selection","assessment","cross22","foil"],"same":["fit","selection","assessment"],
           "long":["selection","assessment"],"frame":["selection","assessment"]}[mode]
    tables={k:[] for k in ("trajectory","lead","blocks","paired","summary","seeds")}
    for role in roles:
        tr,lead,seg=reductions(folder/(role+"-raw.csv.gz"))
        for tab in (tr,lead,seg):
            tab["role"]=role
        if mode in ("long","frame"):
            flow,_,segments=reductions(folder/(role+"-flow.csv.gz"))
            flow["role"]=segments["role"]=role
            tr=pd.concat([tr,flow]);seg=pd.concat([seg,segments])
        a=tr[~tr.arm.str.endswith(("/immediate","/inherited"))]
        tables["paired"].append(compare(a,mode,role))
        tables["trajectory"].append(tr)
        tables["lead"].append(lead)
        tables["blocks"].append(grouped(seg,["role","arm","block"]))
        tables["seeds"].append(grouped(tr,["role","arm","seed"]))
        tables["summary"].append(grouped(tr,["role","arm","channel"]))
        print("reduced",mode,role,flush=True)
    for key,frames in tables.items():
        df=pd.concat(frames)
        if key!="paired":
            df=with_geometry(df)
        compress=key in ("trajectory","lead")
        df.to_csv(folder/(key+".csv"+(".gz" if compress else "")),index=False,float_format="%.11g")


def curves(mode,role,arms,labels,tag):
    figdir=OUT/"figures";figdir.mkdir(exist_ok=True)
    data=pd.read_csv(OUT/mode/"lead.csv.gz")
    data=grouped(data[data.role==role],["arm","lead"]).pivot(index="lead",columns="arm",values="mse")
    for typ in ("mse","rate"):
        fig,ax=plt.subplots(figsize=(10,4),layout="constrained")
        for arm,label in zip(arms,labels):
            if typ=="rate" and arm=="Native":
                continue
            series=1e6*data[arm] if typ=="mse" else 100*(1-data[arm]/data.Native)
            bad=~np.isfinite(series)
            if bad.any():
                label+=f" (fails at {series.index[bad][0]})"
                series=series.where(~bad)
            ax.plot(data.index,series,label=label,linewidth=1.7,marker="." if len(data)==20 else None,
                    color="black" if arm=="Native" else None)
        if typ=="rate":
            ax.axhline(0,color="black",linewidth=.8)
        ax.set(xlabel="Forecast lead (frames)",ylabel="Physical MSE (×10⁻⁶)" if typ=="mse" else "MSE reduction vs. native (%)",
               xlim=(1,len(data)))
        if mode=="frame":
            ax.set_yscale("log" if typ=="mse" else "symlog",**({} if typ=="mse" else {"linthresh":10}))
        ax.grid(alpha=.18);ax.legend(ncol=3,fontsize=8)
        fig.savefig(figdir/(tag+"-"+typ+".png"),dpi=160);plt.close(fig)


def plots(mode):
    if mode in ("cross","same"):
        arms=["Native","SimpleRes-physical","Wide-physical","Tangent-physical","Tangent-standard","Motion-physical"]
        for role in (["assessment","foil"] if mode=="cross" else ["assessment"]):
            curves(mode,role,arms,["Native","SimpleRes, physical","Wide, physical","Tangent, physical",
                        "Tangent, standardized","Motion probe"],mode+"-"+role)
        z=np.load(OUT/mode/"field.npz")
        fig,axes=plt.subplots(2,3,figsize=(11,4.9),layout="constrained")
        amp=max(float(abs(z[k]).max()) for k in ("error","oracle","learned"))
        for ax,key,label in zip(axes.flat,["history","base","truth","error","oracle","learned"],
                    ["Last observation","Backbone","Ground truth","True residual","Tangent oracle","Predicted correction"]):
            residual=key in ("error","oracle","learned")
            opts=dict(vmin=-amp,vmax=amp,cmap="RdBu_r") if residual else dict(vmin=z["truth"].min(),vmax=z["truth"].max(),cmap="viridis")
            im=ax.imshow(z[key],**opts)
            ax.set_title(label,fontsize=10);ax.axis("off")
            fig.colorbar(im,ax=ax,shrink=.8)
        fig.suptitle(f"u velocity | {z['trajectory']} | origin {z['start']} | lead {z['lead']}")
        fig.savefig(OUT/"figures"/(mode+"-field.png"),dpi=145);plt.close(fig)
    elif mode=="long":
        curves(mode,"assessment",["Native","open_SimpleRes-physical@open","closed_SimpleRes-physical@closed",
            "closed_Wide-physical@closed","closed_Tangent-physical@closed","short_Tangent-physical@closed"],
            ["Native","Open SimpleRes","Feedback SimpleRes","Feedback Wide","Feedback Tangent","Short Tangent, feedback"],"block-200")
    else:
        curves(mode,"assessment",["Native","FrameDirect@open","FrameDirect@closed","FrameTangent@open","FrameTangent@closed"],
               ["Native, stride 1","Direct, open","Direct, feedback","Tangent, open","Tangent, feedback"],"frame-200")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("modes",nargs="+",choices=["cross","same","long","frame"])
    args=p.parse_args()
    for mode in args.modes:
        run(mode)
        plots(mode)
