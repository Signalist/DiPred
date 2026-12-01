"""Typeset the registered comparisons from the equal-condition estimates."""
from pathlib import Path
import pandas as pd

ROOT=Path(__file__).resolve().parent
OUT=ROOT/"paper"
ARMS={"mean":"Prefix mean","reference":"Source analog","anchor":"Analog increment","dmd":"Prefix DMD",
      "harmonic":"Prefix harmonic","local_handoff":"Local handoff","full":"Wide FNO","small":"Small FNO",
      "small_handoff":"Small handoff","matched_open":"Matched open","open":"Trained open","linear":"Prefix/reference ridge","handoff":"Wide handoff"}


def make():
    c=pd.read_csv(ROOT/"results/comparisons.csv.gz")
    scores=pd.read_csv(ROOT/"results/by_condition.csv.gz",dtype={"condition":str})
    clock=pd.read_csv(ROOT/"results/clock_contrasts.csv")
    sealed="sealed" in set(c.cohort)
    tags=["forced_test","historical"]+(["sealed"] if sealed else [])
    def effect(tag,arm,base,lo=1,hi=200):
        return c[(c.cohort==tag)&(c.arm==arm)&(c.against==base)&(c.lo==lo)&(c.hi==hi)].iloc[0]
    def sign(x):return f"{x:+.1f}"+r"\%"
    def interval(r):return sign(r.gain)+r" (paired interval "+sign(r.low)+" to "+sign(r.high)+")"
    def put(name,s): (OUT/name).write_text(s+"\n")
    rows=[]
    for arm,name in ARMS.items():
        vals=[effect(t,arm,"mean").mse*1000 for t in tags]
        rows.append(name+" & "+" & ".join(f"{v:.3f}" for v in vals)+(" & --" if not sealed else "")+r" \\")
    put("primary_table.tex","\n".join(rows))
    rows=[]
    for t in tags:
        tagname={"forced_test":"Source","historical":"Tank 5","sealed":"Tank 12"}[t]
        for arm in ["mean","handoff","local_handoff"]:
            v=[effect(t,arm,"mean",lo,hi).mse*1000 for lo,hi in [(1,20),(161,200),(1,400),(1,800),(1,980),(961,980)]]
            rows.append(tagname+" & "+ARMS[arm]+" & "+" & ".join(f"{x:.3f}" for x in v)+r" \\")
    put("horizons.tex","\n".join(rows))
    if not sealed:
        put("prospective_abstract.tex","")
        put("prospective.tex","Prospective scoring is pending. The registration and archived assets fix both tests. This draft reports historical results only.")
        put("per_case.tex",r"Pending & -- & -- & -- & -- \\");return
    p=scores.query("cohort=='sealed' and lo==1 and hi==200").pivot(index="condition",columns="arm",values="mse")
    assert len(p)==12 and len(clock.query("cohort=='sealed'"))>0
    joint=int(((p.handoff<p.full)&(p.handoff>p["mean"])).sum())
    full=effect("sealed","handoff","full");mean=effect("sealed","handoff","mean");local=effect("sealed","local_handoff","handoff")
    cl=clock.query("cohort=='sealed' and stride==4 and span=='common_20s' and history=='physical' and future=='physical' and base_history=='index' and base_future=='index'").iloc[0]
    put("prospective_abstract.tex",f"On all twelve prospectively scored new operating conditions of the same tank, the handoff gives {sign(full.gain)} skill against the FNO and {sign(mean.gain)} against the mean. The paired donor-clock intervention gives {sign(cl.gain)} skill at shared physical times in that facility (interval {sign(cl.low)} to {sign(cl.high)}).")
    v=[r"On the twelve registered records the handoff had "+interval(full)+" skill against the full FNO and "+interval(mean)+
       " against the prefix mean. The predicted joint direction occurred in "+str(joint)+" of 12 operating conditions. At frames 161--200 the respective skills were "+
       sign(effect("sealed","handoff","full",161).gain)+" and "+sign(effect("sealed","handoff","mean",161).gain)+".",
       "Replacing only the early neural path by the local harmonic forecast yielded "+interval(local)+" skill relative to the neural handoff, with lower error in "+
       str(int(local.wins))+" of 12 conditions.",
       "In the separate same-facility donor experiment, matching both clocks at stride four gave "+interval(cl)+" skill against indexing both clocks. "+
       str(int(cl.wins))+" of 12 conditions improved. The endpoints, auxiliary donors and physical verification times were common to all four cells. The mean effect was smaller than on the source and its interval included zero. These data do not establish a general clock remedy across facilities. The auxiliary library had access to five earlier tank settings."]
    put("prospective.tex","\n\n".join(v))
    fields=["full","mean","handoff","local_handoff"]
    rows=[f"{float(idx)/100:.2f} & "+" & ".join(f"{r[k]*1000:.3f}" for k in fields)+r" \\" for idx,r in p.iterrows()]
    put("per_case.tex","\n".join(rows))


if __name__=="__main__":make()
