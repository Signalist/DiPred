"""Equal-trajectory summaries, source-locked contrasts, and file-cluster intervals."""
import sys
import numpy as np
import pandas as pd
from .data import OUT,read,records

MEASURES=("mse","dynamic","high","upstream","downstream")
PAIRS={
 "short":[("conditioned","conv40"),("tile16_phase","conv40"),("tile16_phase","tile16_envelope"),
          ("tile16_phase","tile16_fixed"),("conditioned","conditioned_no_d"),("conditioned","envelope"),
          ("conditioned","orderless"),("spectral","no_d"),("spectral","random_shell"),("rank4","energy4"),
          ("neural-state","neural-local"),("neural-local_geom","neural-local"),("neural-state_geom","neural-state"),
          ("neural-state_geom","neural-state_random"),("hind_defect","hind_refit"),("hind_both","hind_overlap")],
 "unobserved":[("episode_plain","raw"),("episode_plain","episode_current"),("episode_current","episode_current_cross"),
               ("episode_current","conditioned"),("episode_complete","episode_current"),("episode_prior","episode_current"),
               ("episode_complete","episode_complete_mask"),("episode_complete","episode_complete_shuffle")],
 "lttta":[("episode_pooled_prior","episode_pooled_current"),("episode_pooled_prior","episode_pooled_prior_mean"),
          ("episode_pooled_prior","episode_pooled_prior_scrambled"),("episode_pooled_prior","tile16_phase"),
          ("episode_current","episode_current_cross"),("episode_complete","episode_current"),("episode_plain","raw")]
}


def collect(role):
    files,leads,seeds=[],[],[]
    for task in ("short","unobserved","lttta"):
        prefix=f"short-{role}-" if task=="short" else f"long-{role}-{task}-"
        for path in sorted(OUT.glob(prefix+"*.csv.gz")):
            name,s=path.name[len(prefix):-len(".csv.gz")].rsplit("-",1)
            z=pd.read_csv(path)
            assert np.isfinite(z[list(MEASURES)].values).all()
            ident=dict(role=role,task=task,name=name,seed=int(s))
            z["mean_component"]=z.mse-z.dynamic  # Only interpretable averaged over complete blocks.
            cols=list(MEASURES)+["mean_component"]
            for segment,mask in [("all",z.lead>0),("tail",z.lead>(10 if task=="short" else 120))]:
                v=z.loc[mask].groupby("file")[cols].mean().reset_index()
                files.append(v.assign(**ident,segment=segment))
            v=z.groupby(["file","lead"])[cols].mean().groupby("lead").mean().reset_index()
            leads.append(v.assign(**ident))
    return pd.concat(files,ignore_index=True),pd.concat(leads,ignore_index=True)


def contrasts(files,role):
    cols=list(MEASURES)+["mean_component"]
    base=files.groupby(["task","name","segment","file"])[cols].mean()
    rec=[];groups=[]
    for task,g in files.groupby("task"):
        names=set(g.name)
        pairs=list(dict.fromkeys([(m,"simple") for m in sorted(names)]+PAIRS[task]))
        for m,c in pairs:
            if m not in names or c not in names: continue
            for seg in ("all","tail"):
                a=base.loc[(task,m,seg)].sort_index()
                b=base.loc[(task,c,seg)].sort_index()
                assert list(a.index)==list(b.index)
                rng=np.random.default_rng(2117)
                ix=rng.integers(len(a),size=(5000,len(a)))
                for metric in cols:
                    if metric=="mean_component" and seg=="tail" and task=="short": continue
                    av,bv=a[metric].values,b[metric].values
                    gain=100*(1-av.mean()/bv.mean())
                    sims=100*(1-av[ix].mean(1)/bv[ix].mean(1))
                    lo,hi=np.quantile(sims,[.025,.975])
                    rec.append(dict(role=role,task=task,method=m,reference=c,segment=seg,metric=metric,
                                    files=len(a),wins=int((av<bv).sum()),mse_or_power=av.mean(),reference_power=bv.mean(),
                                    gain_pct=gain,lo=lo,hi=hi))
                    if metric=="mse" and seg=="all":
                        group=np.array([f.split("_")[0] for f in a.index])
                        for k in sorted(set(group)):
                            sel=group==k
                            omit=~sel
                            groups.append(dict(role=role,task=task,method=m,reference=c,group=k,files=sel.sum(),
                                               gain_pct=100*(1-av[sel].mean()/bv[sel].mean()),
                                               leave_group_out=100*(1-av[omit].mean()/bv[omit].mean()) if omit.any() else np.nan))
    return pd.DataFrame(rec),pd.DataFrame(groups)


def main(roles):
    for role in roles:
        files,leads=collect(role)
        tab,groups=contrasts(files,role)
        for name,z in [("files",files),("leads",leads),("contrasts",tab),("groups",groups)]:
            z.to_csv(OUT/f"summary-{role}-{name}.csv.gz",index=False)
        if role in ("test","cylinder"):
            lock=read(OUT/"lock.json")
            expected=lock["final" if role=="test" else "external"]
            for task,names in expected.items():
                assert set(files[files.task==task].name)==set(names)
                for name in names:
                    q=files.query("task==@task and name==@name and segment=='all'")
                    assert len(q)==(12 if role=="test" else 7)*(1 if name=="raw" else 3)
        primary=read(OUT/"lock.json")["winner"]
        print(role,tab[(tab.reference=="simple")&(tab.metric=="mse")&(tab.segment=="all")&
                       (tab.apply(lambda r:r.method==primary[r.task],axis=1))][["task","gain_pct","lo","hi","wins"]].to_string(index=False))


if __name__=="__main__":
    main(sys.argv[1:] or ["calibration","test","cylinder"])
