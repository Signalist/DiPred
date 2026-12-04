"""Equal-trajectory comparisons, signed path allocations and source fit diagnostics."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from .common import PRIMARY,OUT,PRIOR,loadjson

def collapse(q,keys):
    # Average seeds as losses within each file. Never ensemble their issued fields.
    return q.groupby(keys,as_index=False)[list(MET)].mean()

MET=("mse","mean","dynamic","increment","A_raw","Q_raw","A_none","Q_none","A_full","Q_full","A_g0","Q_g0",
     "A_mean","Q_mean","A_dynamic","Q_dynamic")

def paired(q,extra=()):
    cols=["role","back",*extra]
    outputs=[]
    for key,v in q.groupby(cols):
        x=v.pivot(index="file",columns="arm",values="mse")
        ids=np.random.default_rng(7342).integers(len(x),size=(5000,len(x)))
        for name,y in x.items():
            for ref in ("raw","base_none","base_full","old_joint","g0","earlier_observation"):
                a=y.to_numpy();b=x[ref].to_numpy()
                dist=100*(1-a[ids].mean(1)/b[ids].mean(1))
                lo,hi=np.quantile(dist,[.025,.975])
                outputs.append(dict(zip(cols,key),arm=name,ref=ref,MSE=a.mean(),reference_MSE=b.mean(),
                           gain=100*(1-a.mean()/b.mean()),lo=lo,hi=hi,wins=int((a<b).sum()),files=len(x)))
    return pd.DataFrame(outputs)

def run():
    cases=[];leads=[];states=[];chans=[];first=[];seeds=[];edges=[]
    for back in PRIMARY:
        for role in ("dev","test"):
            q=pd.read_csv(OUT/f"frames-{role}-{back}.csv.gz")
            if loadjson(OUT/f"gate-{back}.json")["promote"]:
                q=pd.concat([q,pd.read_csv(OUT/f"gated-frames-{role}-{back}.csv.gz")],ignore_index=True)
            assert not q.duplicated(["file","window","model","channel","lead"]).any()
            q["arm"]=q.model.str.replace(r"_(42|7|109)$","",regex=True)
            cold=q[q.window==1];assert (cold.A_raw==0).all() and (cold.Q_raw==0).all()
            for period,z in [("all",q),("cold",cold),("first_pair",q[q.window==2])]:
                first.append(collapse(z,["file","arm"]).assign(back=back,role=role,period=period))
            q=q[q.window>1]
            for acc,keys in [(cases,["file","re","arm"]),(leads,["file","arm","lead"]),
                              (states,["file","arm","flow_bin"]),(chans,["file","arm","channel"]),
                              (seeds,["file","model"])]:
                acc.append(collapse(q,keys).assign(role=role,back=back))
            v=pd.read_csv(OUT/f"connections-{role}-{back}.csv.gz")
            edge=v.groupby(["old_lead","future_lead","offset"],as_index=False)[["A","Q_share"]].sum()
            # Sum input channels, average output channels and files. Sum over old leads and offsets.
            edge[["A","Q_share"]]/=2*v.file.nunique()
            edges.append(edge.assign(back=back,role=role))
    c=pd.concat(cases);c.to_csv(OUT/"files.csv",index=False)
    paired(c).to_csv(OUT/"paired.csv",index=False)
    def aggregate(items,keys,name):
        q=pd.concat(items);v=collapse(q,["role","back","arm",*keys])
        x=v[v.arm=="raw"][["role","back",*keys,"mse"]].rename(columns={"mse":"raw_mse"})
        v=v.merge(x,on=["role","back",*keys]);v["rho"]=100*(1-v.mse/v.raw_mse)
        v.to_csv(OUT/name,index=False)
        return v
    overall=aggregate(cases,[],"matrix.csv");aggregate(cases,["re"],"by-re.csv")
    lead=aggregate(leads,["lead"],"by-lead.csv");aggregate(chans,["channel"],"by-channel.csv")
    aggregate(states,["flow_bin"],"by-flow.csv");aggregate(first,["period"],"cold-and-all.csv")
    pd.concat(seeds).to_csv(OUT/"seed-files.csv.gz",index=False)
    edges=pd.concat(edges);edges.to_csv(OUT/"connections.csv.gz",index=False)
    # Data points per file, not individual pixels, define the uncertainty unit.
    selected=["base_none","mean","dynamic","diagonal","base_full","innovation1","earlier_observation","combined"]
    fig,axes=plt.subplots(2,3,figsize=(13,7.3),constrained_layout=True)
    for ax,back in zip(axes.T,PRIMARY):
        v=lead.query("role=='test' and back==@back")
        for name in selected:
            z=v[v.arm==name];ax[0].plot(z.lead,z.rho,label=name)
        ax[0].set(title=back,xlabel="Future lead",ylabel="Gain vs raw (%)")
        edge=edges.query("back==@back and role=='test'").groupby(["old_lead","future_lead"]).A.sum().unstack()
        vmax=abs(edge.to_numpy()).max()*1e6
        im=ax[1].imshow(edge*1e6,cmap="RdBu_r",vmin=-vmax,vmax=vmax,extent=(.5,20.5,20.5,.5),aspect="auto")
        ax[1].set(xlabel="Future lead",ylabel="Previous lead");fig.colorbar(im,ax=ax[1])
    axes[0,0].legend(fontsize=6,ncol=2);fig.savefig(OUT/"leads-and-transfer.png",dpi=150);plt.close(fig)
    fig,ax=plt.subplots(1,3,figsize=(12,3.6),constrained_layout=True)
    for a,back in zip(ax,PRIMARY):
        v=pd.read_csv(OUT/f"matched-{back}.csv")
        for name in ("full","mean","dynamic","diagonal"):
            t=v[v.method==name].sort_values("ridge")
            a.plot(range(4),t.train_mse*1e6,"--",alpha=.6,color=(line:=a.plot(range(4),t.val_mse*1e6,label=name)[0]).get_color())
        a.set(xticks=range(4),xticklabels=["0","1e-5",".001",".01"],xlabel="Ridge",title=back)
    ax[0].set_ylabel("Physical MSE × 1e6");ax[0].legend(fontsize=7);fig.savefig(OUT/"source-fit.png",dpi=145);plt.close(fig)

if __name__=="__main__":run()
