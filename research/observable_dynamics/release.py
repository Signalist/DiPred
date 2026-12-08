"""Validate published tables against raw statistics and hash the release files."""
import json
import re
from pathlib import Path
import pandas as pd
from .common import HERE,OUT,ROOT,sha,write
from .score import BASE


def main():
    out=OUT/"release-checks.json"
    report=(HERE/"REPORT.md").read_text()
    agg=pd.read_csv(OUT/"aggregate.csv").set_index(["role","task","method"])
    paired=pd.read_csv(OUT/"paired.csv").set_index(["role","task","method","reference"])
    checked=0
    for task,legacy in BASE.items():
        frame=lambda name: agg.loc[("test",task,name),"mse"]*1e6
        cells=[f"{frame(name):.2f}" for name in ("raw","simple",legacy,"age-learned")]
        for ref in ("simple",legacy):
            g=paired.loc[("test",task,"age-learned",ref)]
            cells.append(f"{g.gain:.2f} [{g.lo:.2f}, {g.hi:.2f}]")
        assert " | ".join(cells).replace("-","−") in report,cells
        checked+=len(cells)
        cells=[]
        for role in ("cylinder","reserve","gap"):
            values=[paired.loc[(role,task,"age-learned",r),"gain"] for r in ("simple",legacy)]
            cells.append(" / ".join(f"{v:.2f}" for v in values))
        assert " | ".join(cells).replace("-","−") in report,cells
        checked+=6
    m=pd.read_csv(OUT/"mechanism-paired.csv")
    m=m[m.experiment=="state"].set_index(["role","condition"])
    for cadence in ("0","20","8","4","1"):
        cells=[f'{m.loc[(r,cadence),"gain"]:.2f}' for r in ("test","cylinder","gap")]
        assert " | ".join(cells).replace("-","−") in report
        checked+=len(cells)
    for doc in [HERE/"README.md",HERE/"METHOD.md",HERE/"REPORT.md"]:
        for link in re.findall(r"\]\(([^)]+)\)",doc.read_text()):
            if "://" not in link: assert (doc.parent/link).is_file(),(doc,link)
    assert "research/observable_dynamics/REPORT.md" in (ROOT/"README.md").read_text()
    paths=[p for p in HERE.rglob("*") if p.is_file() and "__pycache__" not in p.parts and p!=out]
    hashes={str(p.relative_to(HERE)):sha(p) for p in sorted(paths)}
    write(out,dict(checked_table_cells=checked,scope="All study files except this manifest and Python bytecode",
                   file_count=len(paths),files=hashes))


if __name__=="__main__":main()
