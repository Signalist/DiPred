"""Summarize temporal transfer, concentration, observable strata, and score identities."""
from collections import defaultdict
from statistics import mean

import numpy as np

from research.corrector_window_study.data import read_json

from .development import keyed_table
from .metrics import grouped, means_with_optional, paired
from .protocol import FOCAL, HISTORICAL, OUT


def summarize(rows,features,thresholds):
    by_axis=grouped(rows,("axis",))
    dimensions=("split","policy","arm")
    windows=by_axis["window",]
    scorings={
        "scores": means_with_optional(windows,dimensions),
        "leads": means_with_optional(by_axis["lead",],(*dimensions,"lead")),
        "trajectories": means_with_optional(windows,(*dimensions,"trajectory","re")),
        "regimes": means_with_optional(windows,(*dimensions,"re")),
        "channels": means_with_optional(by_axis["channel",],(*dimensions,"channel")),
    }
    identities={(r["split"],r["policy"],r["arm"]):r["mse"] for r in scorings["scores"]}
    for key,items in grouped(scorings["leads"],dimensions).items():
        assert sorted(r["lead"] for r in items)==list(range(1,21))
        assert abs(mean(r["mse"] for r in items)-identities[key])<1e-15
    for name,values in scorings.items():
        peers=defaultdict(dict)
        for row in values:
            key=tuple(row.get(k) for k in ("split","policy","lead","channel","trajectory","re"))
            peers[key][row["arm"]]=row["mse"]
        for row in values:
            key=tuple(row.get(k) for k in ("split","policy","lead","channel","trajectory","re"))
            refs=peers[key]
            for col,arm in (("old_ID_pct","ID_TM2"),("own_MSE_pct",row["arm"].replace("_EN","_MSE"))):
                score=refs.get(arm)
                row[col]=100*(1-row["mse"]/score) if score else None
        keyed_table(OUT/f"{name}.csv",values)
    gain_axes=(*dimensions,"axis","lead","channel","mode")
    focal=[r for r in rows if r["arm"] in FOCAL and r["policy"]=="fixed"]
    each=[]
    for scope,extra in (("global",()),("trajectory",("trajectory",)),("regime",("re",))):
        each.extend(dict(r,scope=scope) for r in means_with_optional(focal,(*gain_axes,*extra)))
    keyed_table(OUT/"lead_gain_decomposition.csv",each)
    keyed_table(OUT/"contrasts.csv",contrasts(scorings["trajectories"]))
    temporal(windows)
    strata(windows,features,thresholds)
    return scorings


def contrasts(trajectories):
    rows=[]
    for (split,policy),cases in grouped(trajectories,("split","policy")).items():
        scores={(r["arm"],r["trajectory"]):r["mse"] for r in cases}
        tracks=sorted({r["trajectory"] for r in cases})
        names={r["arm"] for r in cases}
        comparisons=[("P1","AE0_EN","B"),("P2","AE0_EN","A0_EN"),("P3","AE1_EN","AE0_EN")]
        comparisons.extend(("P6",arm,control) for arm,control in (("A0_EN_double","A0_EN"),
                            ("AE0_EN_double","AE0_EN"),("AE0_EN_double","A0_EN_double")))
        comparisons.extend(("P7",arm,b) for arm in ("AE0_EN","AE1_EN","ID_TM2","AE0_EN_double") for b in ("B","S3","ID_EN","ID_TM2") if arm!=b)
        if policy.startswith("rule_"):
            winner=read_json(OUT/"selections.json")[policy[5:]]["arm"]
            comparisons.extend(("P5",winner,b) for b in ("B","S3","ID_TM2") if winner!=b)
        for kind,name,control in comparisons:
            if not {name,control}<=names or any((arm,t) not in scores for arm in (name,control) for t in tracks):
                continue
            rows.append(dict(split=split,policy=policy,comparison=kind,arm=name,control=control,
                             **paired([scores[name,t] for t in tracks],[scores[control,t] for t in tracks])))
    return rows


def temporal(windows):
    comparable=[r for r in windows if r["arm"] in FOCAL and r["policy"]=="fixed"]
    unique = {}
    for row in comparable:
        if row["split"] in HISTORICAL:
            key=(row["arm"],row["trajectory"],row["start"])
            if key in unique:
                old=unique[key]
                assert abs(old["mse"]-row["mse"])<2e-10 and abs(old["B_mse"]-row["B_mse"])<2e-10
            else:
                unique[key]=dict(row,split="historical_unique")
    rows,concentration,ablations,oracle=[],[],[],[]
    for (split,arm,trajectory),batch in grouped([*comparable,*unique.values()],("split","arm","trajectory")).items():
        running_b,running_h=0.,0.
        for r in sorted(batch,key=lambda x:x["start"]):
            running_b += r["G_B"]
            running_h += r.get("G_H",0.)
            rows.append(dict(r,cumulative_G_B=running_b,cumulative_G_H=running_h,
                         improvement_B_pct=100*r["G_B"]/r["B_mse"],
                         improvement_A0_pct=100*r["G_H"]/r["A0_mse"] if r.get("A0_mse") else None))
    keyed_table(OUT/"temporal_transfer.csv",rows)
    for (split,arm),batch in grouped(rows,("split","arm")).items():
        for axis,base,gain in (("B","B_mse","G_B"),("A0_EN","A0_mse","G_H")):
            if base not in batch[0]:
                continue
            tracks={t[0]:dict(gain=mean(r[gain] for r in items),mse=mean(r["mse"] for r in items),
                    baseline=mean(r[base] for r in items),re=items[0]["re"]) for t,items in grouped(batch,("trajectory",)).items()}
            positive=sorted(((v["gain"],t) for t,v in tracks.items() if v["gain"]>0),reverse=True)
            pos=sum(v for v,_ in positive)
            neg=sum(min(v["gain"],0) for v in tracks.values())
            concentration.append(dict(split=split,arm=arm,baseline=axis,tracks=len(tracks),windows=len(batch),
                improved_tracks=len(positive),improved_windows=sum(r[gain]>0 for r in batch),positive_gain=pos,negative_gain=neg,
                top_one=positive[0][1] if positive else "",top_one_share=positive[0][0]/pos if pos else None,
                top_two_share=sum(v for v,_ in positive[:2])/pos if pos else None,
                percent=100*(1-mean(v["mse"] for v in tracks.values())/mean(v["baseline"] for v in tracks.values()))))
            exclusions=[("leave_one",[t]) for t in tracks]
            exclusions.extend((f"exclude_top_{i}",[t for _,t in positive[:i]]) for i in (1,2) if len(positive)>=i)
            for scenario,excluded in exclusions:
                kept=[v for t,v in tracks.items() if t not in excluded]
                if kept:
                    ablations.append(dict(split=split,arm=arm,baseline=axis,scenario=scenario,group="|".join(excluded),
                        tracks=len(kept),gain=mean(v["gain"] for v in kept),pct=100*(1-mean(v["mse"] for v in kept)/mean(v["baseline"] for v in kept))))
            for (re,),items in grouped(list(tracks.values()),("re",)).items():
                ablations.append(dict(split=split,arm=arm,baseline=axis,scenario="regime_contribution",group=re,tracks=len(items),
                    gain=sum(v["gain"] for v in items)/len(tracks),pct=100*(1-mean(v["mse"] for v in items)/mean(v["baseline"] for v in items))))
    keyed_table(OUT/"trajectory_concentration.csv",concentration)
    keyed_table(OUT/"trajectory_sensitivity.csv",ablations)
    expected={"B","ID_TM2","AE0_EN","AE1_EN"}
    for (split,trajectory,start),batch in grouped(rows,("split","trajectory","start")).items():
        pool={r["arm"]:r for r in batch if r["arm"] in expected}
        if set(pool)==expected:
            best=min(pool,key=lambda m:pool[m]["mse"])
            oracle.append(dict(split=split,trajectory=trajectory,start=start,winner=best,
                               mse=pool[best]["mse"],B_mse=pool["B"]["mse"]))
    keyed_table(OUT/"oracle_windows.csv",oracle)
    keyed_table(OUT/"oracle_summary.csv",means_with_optional(oracle,("split",)))


def strata(windows,features,thresholds):
    index={(r["split"],r["trajectory"],r["start"]):r for r in features}
    rows=[]
    for (split,arm),batch in grouped([r for r in windows if r["arm"] in FOCAL and r["policy"]=="fixed"],("split","arm")).items():
        if not all((split,r["trajectory"],r["start"]) in index for r in batch):
            continue
        for key,cuts in sorted(thresholds.items()):
            labeled=[dict(r,band=int(np.searchsorted(cuts,index[split,r["trajectory"],r["start"]][key],side="left"))+1) for r in batch]
            for (band,),items in grouped(labeled,("band",)).items():
                summary,=means_with_optional(items,())
                rows.append(dict(split=split,arm=arm,feature=key,band=band,cut1=cuts[0],cut2=cuts[1],
                    coverage_re="|".join(str(x) for x in sorted({r["re"] for r in items})),**summary))
    keyed_table(OUT/"observable_strata.csv",rows)
