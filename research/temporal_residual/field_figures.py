"""Registered source example and independent feedback-path statistics."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from .data import OUT,panel,correction,simple
from .figures import FIG,save


@torch.inference_mode()
def fields():
    h,b,y,meta=panel("validation")
    # First registered origin of the middle attack angle; fixed by metadata alone.
    i=next(i for i,m in enumerate(meta) if m["aoa"]==10 and m["start"]==0)
    d=correction(simple(42),h[i:i+1],b[i:i+1])[0,1]
    r=(y[i]-b[i])[1]
    signals=[r,d,r-d];ts=(0,5,11,19)
    bound=max(float(s[list(ts)].abs().max()) for s in signals)
    fig,axs=plt.subplots(3,4,figsize=(9,4.6),constrained_layout=True)
    for iy,(sig,name) in enumerate(zip(signals,("True residual","SimpleRes output","Remaining error"))):
        for ix,t in enumerate(ts):
            ax=axs[iy,ix]
            im=ax.imshow(sig[t].cpu(),cmap="RdBu_r",vmin=-bound,vmax=bound,origin="lower",interpolation="nearest")
            if ix==0: ax.set_ylabel(name)
            if iy==0: ax.set_title(f"Lead {t+1}")
            ax.set(xticks=[],yticks=[])
    fig.suptitle(f"Transverse velocity · {meta[i]['file']} · origin 0")
    fig.colorbar(im,ax=axs,label="Physical velocity",shrink=.8)
    save(fig,"registered-fields.png")


def feedback():
    z=pd.concat([pd.read_csv(f) for f in OUT.glob("feedback-test-*.csv.gz")])
    g=z.groupby(["method","path","block"]).mean(numeric_only=True)
    fig,axs=plt.subplots(1,3,figsize=(10.7,3.15),constrained_layout=True)
    for kind,path,label,c in (("simple","own","SimpleRes","#cb7439"),("episode_plain","simple","Readout on SimpleRes path","#7467a7"),("episode_plain","own","Readout with feedback","#007a76")):
        a=g.loc[kind,path]
        axs[0].plot(a.index,1e4*a.mse,label=label,c=c)
        axs[1].plot(a.index,1e4*a.mean_mse,c=c)
        axs[2].plot(a.index,100*a.field_dynamic/a.true_dynamic,c=c)
    for ax,title,unit in zip(axs,("A   Total error","B   Window-mean error","C   Retained temporal power"),
                         ("Physical MSE × 10⁴","Physical MSE × 10⁴","% of measured fluctuation power")):
        ax.set(xlabel="Free-running window",title=title,ylabel=unit,xticks=[1,3,5,7,9])
    axs[0].legend(frameon=False,fontsize=7)
    save(fig,"feedback-mechanism.png")


if __name__=="__main__":
    FIG.mkdir(exist_ok=True)
    fields();feedback()
