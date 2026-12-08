"""Map each prespecified intervention to its matched comparison and uncertainty."""
import pandas as pd
from .record import OUT,read


def main():
    paired=pd.read_csv(OUT/"paired.csv").set_index(["role","task","metric","method","reference"])
    rows=[]
    def record(family,role,section,comparison,effect,lo,hi,n,units,scope):
        rows.append(dict(family=family,panel=role,section=section,contrast=comparison,estimate=effect,
            lo=lo,hi=hi,n_files=n,units=units,decision="KEEP_RESEARCH",interpretation=scope))
    contrasts=[
        ("W","short","W-WARP-1400","W-MIX-1400","displacement versus same-cell temporal mixing"),
        ("W","lttta","W-WARP-1400","W-MIX-1400","displacement versus same-cell temporal mixing"),
        ("F","short","F-POLE-1400","F-FIR-1400","persistent hidden state versus one-lag drive"),
        ("F","lttta","F-POLE-1400","F-FIR-1400","persistent hidden state versus one-lag drive"),
        ("V","lttta","V-FULL-1400","V-NULL-1400","shifted physical signals at identical issue cost"),
        ("V","lttta","V-FULL-1400","V-OVER-1400","additional value of measured recent defect"),
        ("J-distribution","unobserved","J-F-180","J-T-180","fixed versus real history; one common seed"),
        ("J-policy","unobserved","J-R-520","J-F-520","current versus once-sampled policy"),
        ("J-gradient","unobserved","J-G-520","J-R-520","live cross-window gradient versus detach"),
        ("J-condition","unobserved","J-G-180","J-C-180","inferred gate versus counter, one common seed"),
        ("J-center","unobserved","J-Z-180","J-T-180","centered versus unconstrained measured-history fit"),
        ("S","short","S-NR-1000","S-D-1000","nonlinear recurrence versus matched direct"),
        ("M","unobserved","M-ANCH-850","M-CURRENT-850","ordered measured initial history versus current-history oscillator")]
    for family,task,name,ref,scope in contrasts:
        for role in ("calibration","test","cylinder"):
            for metric in ("dynamic","mse"):
                x=paired.loc[(role,task,metric,name,ref)]
                record(family,role,task+" "+metric,name+" / "+ref,x.gain,x.lo,x.hi,x.n,"% reduction",scope)
    for _,x in pd.read_csv(OUT/"oracle/state-effects.csv").query("section=='tail'").iterrows():
        record("S-refresh",x.role,"A tail","%s refresh=%d / SimpleRes"%(x.kind,x.refresh),x.gain,x.lo,x.hi,x.files,"% reduction","Refresh 0 legal, 20 first only, 4 intermittent, 1 every frame")
    for _,x in pd.read_csv(OUT/"oracle/innovation-effects.csv").query("view!='zero'").iterrows():
        record("I-X",x.role,"A innovation",x["view"]+" / zero",x.gain,x.lo,x.hi,x.files,"% reduction","Held-out true-state one-step transition innovation")
    for _,x in pd.read_csv(OUT/"oracle/two-state-vs-duplicate.csv").iterrows():
        record("I2","calibration","A tail","true ordered pair / refit duplicate",x.gain,x.lo,x.hi,x.files,"% reduction","Same first two true residuals at evaluation")
    for _,x in pd.read_csv(OUT/"oracle/anchor-inertia-effects.csv").query("section=='tail' and family=='anchor'").iterrows():
        record("ANCH","calibration","A tail",x.training+" "+x.reveal+" / SimpleRes",x.gain,x.lo,x.hi,x.files,"% reduction","First-true-state training; subsequent predictions autonomous")
    pd.DataFrame(rows).to_csv(OUT/"mechanisms.csv",index=False)


if __name__=="__main__":main()
