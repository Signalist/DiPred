"""Offline by default. --ref CL reads exactly the same arrays from GitHub."""
import argparse
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from read_case import Dataset,HERE

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--root",default=HERE);ap.add_argument("--ref");ap.add_argument("--out",default="comparison.png")
    ap.add_argument("--lead",type=int,default=180);ap.add_argument("--channel",choices=["u","v"],default="v")
    a=ap.parse_args()
    if not 1<=a.lead<=180:ap.error("lead must be in [1,180]")
    ds=Dataset(a.root,a.ref);methods=[("episode_plain",7),("FIXED",719),("J-G",811)]
    cases=[ds.find("B",m,file="9843_0.5.h5",seed=s) for m,s in methods]
    g=ds.json(cases[0]["grid"]);x,y=[ds.array(g[k]) for k in ("x","y")]
    truth=ds.physical(cases[0],"truth_future")
    pred=[ds.physical(c,"prediction") for c in cases]
    c=("u","v").index(a.channel);t=a.lead-1
    fields=[z[c,t] for z in [truth]+pred]
    errors=[z[c,t]-truth[c,t] for z in pred]
    def show(ax,field,limit):
        im=ax.pcolormesh(x,y,field,cmap="RdBu_r",vmin=-limit,vmax=limit,shading="nearest",rasterized=True)
        ax.set_aspect("equal");return im
    fig,axes=plt.subplots(2,4,figsize=(13,5.7),constrained_layout=True)
    lim=max(float(np.max(abs(v))) for v in fields)
    el=max(float(np.max(abs(v))) for v in errors)
    for ax,f,n in zip(axes[0],fields,["Truth"]+[m for m,_ in methods]):
        im=show(ax,f,lim);ax.set_title(n)
    fig.colorbar(im,ax=list(axes[0]),label=f"{a.channel} · source velocity unit")
    for ax,f in zip(axes[1,1:],errors):im=show(ax,f,el);ax.set_title("Prediction − truth")
    fig.colorbar(im,ax=list(axes[1,1:]),label="Velocity error")
    for (name,_),z in zip(methods,pred):
        axes[1,0].plot(np.arange(1,181),((z.astype("f8")-truth)**2).mean((0,2,3)),label=name)
    axes[1,0].set(xlabel="Lead",ylabel="Physical MSE",yscale="log");axes[1,0].legend(fontsize=7)
    fig.suptitle(f"9843_0.5.h5 · closed loop · lead {a.lead}")
    fig.savefig(a.out,dpi=150);plt.close(fig)
if __name__=="__main__":main()
