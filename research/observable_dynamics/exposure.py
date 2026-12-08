"""Audit registered cylinder origins against additional materialized historical forecast histories."""
import json
from collections import defaultdict
from pathlib import Path
from .common import HERE,ROOT,write,read,sha


def main():
    reg=read(HERE/"reservation.json")
    ts=ROOT.parent/"DiPred-TS"
    old=ts/".cache/error-context-deps/research"
    paths=list((old/"neural_error_context").glob("*cache.json"))
    paths+=list((old/"transferable_residuals").glob("*cache.json"))
    paths+=list((ts/"research/autoresearch_error_context/frozen_eval").glob("data*.json"))
    seen=defaultdict(set);checks={}
    def walk(obj):
        if isinstance(obj,dict):
            f=obj.get("file","")
            if f in reg["files"] and obj.get("domain")=="numerical_cylinder":
                rate=int(obj.get("rate",1))
                starts=obj.get("origins",[obj["origin"]] if "origin" in obj else [])
                for o in starts: seen[f].add((int(o)*rate,rate))
            for v in obj.values():
                if isinstance(v,(list,dict)): walk(v)
        elif isinstance(obj,list):
            for r in obj:
                if isinstance(r,(list,dict)): walk(r)
    for p in paths:
        walk(json.loads(p.read_text()));checks[str(p.relative_to(ts))]=sha(p)
    rows=[]
    for f in reg["files"]:
        # Score prior exposure conservatively over the entire 40-sample interval.
        covered=set()
        for start,rate in seen[f]: covered.update(range(start,start+40*rate))
        unavailable=covered.union(*(range(o,o+200) for o in reg["origins"]))
        opts=[s for s in range(998-200+1) if all(t not in unavailable for t in range(max(0,s-4),s+204))]
        gap=opts[len(opts)//2] if opts else None
        rows.append(dict(file=f,historic_origins_rates=sorted(seen[f]),temporal_gap_origin=gap,
            reserved_overlap=[len(set(range(o,o+200))&covered) for o in reg["origins"]]))
    write(HERE/"overlap-audit.json",dict(rows=rows,scanned=checks,
          scope="Raw base-0.02 frame intervals. Gap origin is deterministic median admissible start, no velocity fields read. Historical short inputs plus labels cover 40 samples; additional unindexed use cannot be excluded."))


if __name__=="__main__": main()
