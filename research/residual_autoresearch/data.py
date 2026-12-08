"""Rebuildable training episodes with explicit split, content checksum and source binding."""
import hashlib
import torch
from research.temporal_residual.episode import training_fields
from .record import CACHE,OUT,sha,read,write


def long_fit():
    source=sha(OUT/"sources.json")
    p=CACHE/"fit-205-episodes.pt"; m=p.with_suffix(".json")
    if p.exists() and m.exists():
        info=read(m)
        if info["source"]==source and info["sha256"]==sha(p): return torch.load(p,map_location="cuda")
    raw=training_fields()
    tmp=p.with_suffix(".tmp")
    torch.save(raw.cpu(),tmp);tmp.replace(p)
    info=dict(source=source,sha256=sha(p),protocol="205 fit-only true initialization and supervised targets, 200 frames",shape=list(raw.shape))
    write(m,info);write(OUT/"fit-episodes-source.json",info)
    return raw
