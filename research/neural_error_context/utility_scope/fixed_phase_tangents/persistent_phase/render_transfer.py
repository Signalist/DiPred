"""Plot the same displacement mechanism on observed and unobserved targets."""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image
import pandas as pd

from fit_phase import save
from score_phase_tangents import boot, gain
from score_transfer import panels
from stage_refinement_fields import filestamp
from transfer_bridge import OUT

SCOPES={"measured_original":"Original measured","measured_expanded":"Expanded measured","poitiers":"Old Poitiers"}


def early_late():
    parts=[]
    for scope,q in panels():
        p=q[(q.task=="future")&(q.variant=="signed")]
        for name,a in (("first",p[p.lead.eq(1)]),("early5",p[p.lead.le(5)]),("late5",p[p.lead.ge(16)])):
            t=a.groupby(["group","file","seed"])[["calibrated","reference"]].mean().groupby(["group","file"]).mean()
            parts.append(dict(scope=scope,band=name,**boot(t,gain)))
    return pd.DataFrame(parts)


def run():
    x=pd.read_csv(OUT/"lead_curves.csv")
    dest=OUT/"figures"
    dest.mkdir(exist_ok=True)
    fig,axes=plt.subplots(1,2,figsize=(10,4),constrained_layout=True)
    colors=dict(zip(SCOPES,plt.rcParams["axes.prop_cycle"].by_key()["color"]))
    for ax,task,n,title in zip(axes,("short","future"),(4,20),("Observed auxiliary targets","Future issued targets")):
        for scope,panel in SCOPES.items():
            for name,fmt in (("signed","-"),("shifted","--")):
                p=x[(x.task==task)&(x.scope==scope)&(x.variant==name)].sort_values("lead")
                assert p.lead.tolist()==list(range(1,n+1))
                ax.plot(p.lead,p.calibrated_pct,fmt,marker="." if n==20 else "o",ms=4,lw=1.45,
                        color=colors[scope],label=panel if name=="signed" else None)
        ax.set(title=title,xlabel="Target frame",xticks=[1,2,3,4] if n==4 else [1,5,10,15,20])
        ax.axhline(0,color="#777777",lw=.8)
        ax.grid(axis="y",alpha=.2)
    axes[0].set_ylabel("MSE reduction (%)")
    axes[0].legend(fontsize=7,loc="lower right",framealpha=.92,edgecolor="none")
    axes[1].plot([],[],color="#555555",label="Aligned observations")
    axes[1].plot([],[],"--",color="#555555",label="Spatially shifted observations")
    axes[1].legend(fontsize=7,loc="lower right",frameon=False)
    fig.savefig(dest/"short_to_future.png",dpi=150)
    plt.close(fig)
    assert Image.open(dest/"short_to_future.png").size==(1500,600)
    early_late().to_csv(dest/"future_frame_bands.csv",index=False)
    save(dest,code=filestamp(__file__),new_native_denoises=0,new_confirmation_opened=0)


if __name__=="__main__":
    run()
