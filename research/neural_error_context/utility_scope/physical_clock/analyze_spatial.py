"""File-level spatial direction contrasts on full and common physical times."""
import pandas as pd

from spatial_probe import ARMS,HERE
from analyze_alignment import paired
from fit_probe import targets


def run():
    raw=pd.read_csv(HERE/"spatial_oracle_leads.csv.gz",low_memory=False)
    both=raw[raw.role.eq("sim_validation") &
             ((raw.rate.eq(1)&raw.lead.mod(2).eq(0)) | (raw.rate.eq(2)&raw.lead.le(10)))]
    rows=[]
    for full,label in ((raw,"full"),(both,"shared")):
        for center,c in full.groupby("center"):
            p=c.groupby(["role","domain","rate","file","group","arm"])[["mse","dynamic","lag1","lag4"]].mean().reset_index()
            bands=[(scope,p[targets(p,scope)]) for scope in ("cylinder_low","cylinder_high")]
            for domain,d in [("all",p),*list(p.groupby("domain")),*bands]:
                for arm in ARMS:
                    for ref in ("frozen",)+tuple(a for a in ARMS if a!=arm):
                        m=paired(d,"mse","arm",arm,ref)
                        if m:
                            rows.append(dict(center=center,windows=label,domain=domain,
                                             arm=arm,reference=ref,**m))
    pd.DataFrame(rows).to_csv(HERE/"spatial_oracle_intervals.csv",index=False)
    geo=pd.read_csv(HERE/"spatial_oracle_geometry.csv")
    file=geo.groupby(["center","domain","file","arm"])[["overlap","shared_active"]].mean().reset_index()
    file.to_csv(HERE/"spatial_geometry_files.csv",index=False)
    file.groupby(["center","domain","arm"])[["overlap","shared_active"]].mean().to_csv(HERE/"spatial_geometry_domains.csv")


if __name__=="__main__":
    run()
