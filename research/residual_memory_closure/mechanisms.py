"""Keep source mechanism evidence distinct from the registered deployment decisions."""
import numpy as np
import pandas as pd
import torch
from .common import OUT,MODELS,SEEDS
from .lock import verify


def build():
    p=pd.read_csv(OUT/"tables/paired.csv");rows=[]
    def add(task,question,method,ref,scope,metric,gain,lo,hi,decision,evidence):
        rows.append((task,question,method,ref,scope,metric,gain,lo,hi,decision,evidence))
    def comparison(task,question,method,ref,interpretation):
        q=p[(p.role=="calibration")&(p.task==task)&(p.metric=="dynamic")&(p.method==method)&(p.reference==ref)]
        if len(q):
            v=q.iloc[0]
            add(task,question,method,ref,"source calibration","dynamic MSE",v.gain,v.lo,v.hi,
                "KEEP_RESEARCH" if v.gain>0 else "DROP",interpretation+f" ({int(v.files)} files, {int(v.seeds)} paired seeds)")
    for t in ["short","lttta"]:
        comparison(t,"within-group order, convolution","direct-FULL","direct-POOL","same input/output shapes and update budget")
        comparison(t,"within-group order, regional regression","direct-RFULL","direct-RPOOL","same regional normal-equation size")
        comparison(t,"nested detail regulation","direct-RSHRINK","direct-RLOW","same trajectory-resampled source fit and low-band penalty")
        comparison(t,"regional coefficient sharing","direct-RFULL","direct-RTIED","matched full-order input; different free regression coefficients")
    for t in ["unobserved","lttta"]:
        comparison(t,"persistent state versus retrained current re-encoding",t+"-CARRY",t+"-RESET","common initial physical scale")
        for mode in ["zero","reset","initial","freeze","no-state"]+(["no-reveal"] if t=="lttta" else []):
            comparison(t,"inference intervention",t+"-CARRY/"+mode,t+"-CARRY","positive gain here favors masking; one trained head")
    comparison("unobserved","longer fit, independent state","unobserved-CARRY260","unobserved-RESET260","matched four validation checkpoints")
    for k in ["OPEN","FIXED","TEACHER","DAMP"]:
        comparison("unobserved","source refit", "unobserved-"+k,"unobserved-CARRY","bounded own-policy comparator; one seed")
    comparison("lttta","remove observation update and refit","lttta-NOREVEAL","lttta-CARRY","strong foundation still receives its legal prior")
    if (OUT/"phase/paired.csv").exists():
        z=pd.read_csv(OUT/"phase/paired.csv",dtype={"seed":str,"leads":str})
        for v in z[(z.seed=="paired")&(z.leads=="tail")&(z.metric=="mse")].itertuples():
            add("short","legal update at lead five",v.method,v.reference,"source calibration","lead 6-20 MSE",v.gain,v.lo,v.hi,
                "KEEP_RESEARCH" if v.gain>0 else "DROP","frozen S-NT, publications from legal inputs")
    dest=OUT/"mechanisms.csv"
    pd.DataFrame(rows,columns="task question method comparator scope metric gain lo hi decision evidence".split()).to_csv(dest,index=False)
