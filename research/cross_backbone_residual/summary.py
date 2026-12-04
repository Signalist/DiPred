"""Equal-file comparisons, paired intervals, and training/physical lead curves."""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from .evaluate import read_frames
from .data import ARMS,PRIMARY,OUT,loadjson
from .train import TRACES

MET=["mse","raw","A","Q","mean_mse","dynamic","A_mean","Q_mean","A_dynamic","Q_dynamic","increment","failed"]

def decode(label):
    if label=="raw":return ("raw",0,"base","point")
    single=label.endswith("_single")
    if single:label=label[:-7]
    kind,seed,tag=label.split("-")
    return kind,int(seed),tag,("single" if single else "point")

def add_scores(v):
    v=v.copy()
    v["rho"]=100*(1-v.mse/v.raw)
    v["gain"]=v.raw-v.mse
    v["cosine"]=v.A/(2*np.sqrt(v.raw*v.Q.where(v.Q>0)))
    return v

def contrast(v,name,model,ref):
    # Seed-average paired physical errors within whole files; sample files together.
    a,b=model.align(ref,join="inner")
    if len(a)!=len(v.file.unique()):raise ValueError("Missing paired file")
    ix=np.random.default_rng(2419).integers(len(a),size=(5000,len(a)))
    sample=100*(1-a.values[ix].mean(1)/b.values[ix].mean(1))
    return dict(comparison=name,gain=100*(1-a.mean()/b.mean()),lo=np.quantile(sample,.025),
                hi=np.quantile(sample,.975),wins=int((a<b).sum()),files=len(a))

def main():
    rank=loadjson(OUT/"screen-selection.json");cases=[];leads=[];windows=[];paired=[]
    for back in ARMS:
        for role in ("dev","test"):
            q=read_frames(role,back)
            assert set(q.lead)==set(range(1,21)) and q.window.nunique()==30 and q.file.nunique()==12
            names=pd.DataFrame([dict(model=s,**dict(zip(("kind","seed","tag","draw"),decode(s)))) for s in q.model.unique()])
            q=q.merge(names,validate="many_to_one",on="model")
            idx=["kind","seed","tag","draw"]
            for period,z in [("all",q),("cold",q[q.window==1]),("first_pair",q[q.window==2]),("warm",q[q.window>1])]:
                a=z.groupby(["file","re","aoa","channel"]+idx)[MET].mean().reset_index()
                cases.append(a.assign(back=back,role=role,period=period))
            warm=q[q.window>1]
            a=warm.groupby(["file","channel","lead"]+idx)[MET].mean().reset_index()
            leads.append(a.assign(back=back,role=role))
            a=q.groupby(["file","window"]+idx)[MET].mean().groupby(["window"]+idx).mean().reset_index()
            windows.append(a.assign(back=back,role=role))
    c=pd.concat(cases,ignore_index=True)
    L=pd.concat(leads,ignore_index=True);W=pd.concat(windows,ignore_index=True)
    for df,name in [(c,"files"),(L,"file-leads"),(W,"windows")]:
        add_scores(df).to_csv(OUT/(name+".csv.gz"),index=False,float_format="%.10g")
    keys=["back","role","kind","tag","draw","period"]
    s=add_scores(c.groupby(keys)[MET].mean().reset_index())
    s.to_csv(OUT/"matrix.csv",index=False)
    add_scores(c.groupby(keys+["seed"])[MET].mean().reset_index()).to_csv(OUT/"seeds.csv",index=False)
    for k in ["channel","re"]:
        add_scores(c.groupby(keys+[k])[MET].mean().reset_index()).to_csv(OUT/f"by-{k}.csv",index=False)
    agg=add_scores(L.groupby(["back","role","kind","tag","draw","lead"])[MET].mean().reset_index())
    agg.to_csv(OUT/"leads.csv",index=False)
    for (back,role),v in c.query("period=='warm' and draw=='point'").groupby(["back","role"]):
        def error(kind,tag):
            return v[(v.kind==kind)&(v.tag==tag)].groupby("file").mse.mean()
        raw=error("raw","base")
        for (kind,tag),group in v.groupby(["kind","tag"]):
            if kind!="raw":
                paired.append(dict(back=back,role=role,kind=kind,tag=tag,**contrast(v,"vs_raw",group.groupby("file").mse.mean(),raw)))
        for method,tag,ref,ref_tag in [
            ("spatial_r","ridge","spatial_none","ridge"),("spatial_r","ols","spatial_state","ols"),
            ("spatial_r","ridge","linear_r","ridge"),("linear_r","ridge","linear_none","ridge"),
            ("spatial_r","ridge","joint","confirm"),("spatial_r","ols","conv3","adam"),
            ("conv3","adam","conv3_none","adam"),("conv3","adam","conv3_state","adam")]:
            a=error(method,tag);z=error(ref,ref_tag)
            if len(a) and len(z):paired.append(dict(back=back,role=role,kind=method,tag=tag,
                                      **contrast(v,"vs_"+ref+"_"+ref_tag,a,z)))
        k=rank.get(back,"joint");chosen=error(k,"confirm")
        for kind,tag,name in [(k,"matched_none","vs_matched_none"),(k,"matched_state","vs_matched_state"),
                              ("warm","confirm","vs_warm"),("joint","confirm","vs_joint"),("none","confirm","vs_none")]:
            z=error(kind,tag)
            if len(z):paired.append(dict(back=back,role=role,kind=k,tag="confirm",**contrast(v,name,chosen,z)))
        ts_prior=chosen
        if back in PRIMARY:
            base_kind=loadjson(OUT/f"prior-choice-{back}.json")["chosen"]
            ts_prior=error(base_kind,"ridge" if base_kind=="spatial_r" else "confirm")
        for t in ("clean_ts","joint_ts"):
            z=error(t,"confirm")
            if len(z):paired.append(dict(back=back,role=role,kind=t,tag="confirm",**contrast(v,"vs_prior",z,ts_prior)))
        if len(error("clean_ts","confirm")):
            paired.append(dict(back=back,role=role,kind="clean_ts",tag="confirm",
                          **contrast(v,"vs_joint_ts",error("clean_ts","confirm"),error("joint_ts","confirm"))))
    pd.DataFrame(paired).to_csv(OUT/"paired.csv",index=False)
    traces=[]
    for p in sorted(TRACES.glob("*-curve.csv")):
        back,kind,seed,tag=p.name[:-10].split("-")
        traces.append(pd.read_csv(p).assign(back=back,kind=kind,seed=int(seed),tag=tag))
    tc=pd.concat(traces,ignore_index=True)
    tc["rho"]=100*(1-tc.mse/tc.raw);tc.to_csv(OUT/"training-curves.csv.gz",index=False)
    plot(tc,agg,W,rank)

def plot(tc,L,W,rank):
    fig,axes=plt.subplots(3,3,figsize=(13,10),constrained_layout=True)
    for j,b in enumerate(PRIMARY):
        k=rank[b]
        for kind in dict.fromkeys(["warm","joint",k,"state","clean_ts"]):
            for i,role in enumerate(["fit_probe","validation"]):
                v=tc.query("back==@b and kind==@kind and role==@role and tag=='confirm'").groupby("step").mse.mean()
                axes[i,j].plot(v.index,v.values*1e6,marker=".",label=kind)
            v=L.query("back==@b and role=='test' and kind==@kind and tag=='confirm' and draw=='point'")
            axes[2,j].plot(v.lead,v.rho,label=kind)
        for arm in ("spatial_r","spatial_none"):
            z=L.query("back==@b and role=='test' and kind==@arm and tag=='ridge' and draw=='point'")
            axes[2,j].plot(z.lead,z.rho,label=arm,linestyle="--")
        axes[0,j].set_title(b);axes[0,j].set_xlabel("Updates");axes[1,j].set_xlabel("Updates")
        axes[2,j].set_xlabel("Physical lead");axes[2,j].axhline(0,color=".7",lw=.7)
    for i,label in enumerate(("Training probe MSE × 1e6","Validation MSE × 1e6","Test correction (%)")):
        axes[i,0].set_ylabel(label)
    axes[0,0].legend(fontsize=8);axes[2,0].legend(fontsize=6,ncol=2);fig.savefig(OUT/"training-and-leads.png",dpi=145);plt.close(fig)
    fig,axes=plt.subplots(2,3,figsize=(13,6.5),constrained_layout=True)
    for j,b in enumerate(PRIMARY):
        k=rank[b]
        for tag in ("files25","files50","confirm","width16","width64"):
            z=tc.query("back==@b and kind==@k and role=='validation' and seed==42 and tag==@tag").sort_values("step")
            axes[0,j].plot(z.step,z.rho,marker=".",label=tag)
        for kind in dict.fromkeys(["raw","warm",k,"clean_ts"]):
            z=W.query("back==@b and role=='test' and kind==@kind and tag in ['confirm','base'] and draw=='point'").groupby("window").mse.mean()
            axes[1,j].plot(z.index,z.values*1e6,label=kind)
        z=W.query("back==@b and role=='test' and kind=='spatial_r' and tag=='ridge' and draw=='point'").groupby("window").mse.mean()
        axes[1,j].plot(z.index,z.values*1e6,label="spatial_r",linestyle="--")
        axes[0,j].set_title(b);axes[0,j].set_xlabel("Updates");axes[1,j].set_xlabel("Issued window")
    axes[0,0].set_ylabel("Validation correction (%)");axes[1,0].set_ylabel("Test MSE × 1e6")
    axes[0,0].legend(fontsize=7);axes[1,0].legend(fontsize=7)
    fig.savefig(OUT/"budget-and-stream.png",dpi=145);plt.close(fig)
if __name__=="__main__":main()
