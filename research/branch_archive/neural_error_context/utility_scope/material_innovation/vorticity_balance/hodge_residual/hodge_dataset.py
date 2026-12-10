"""Attach per-original metric spacing to the existing verified velocity caches."""
from pathlib import Path

import torch

from acquire_poitiers import sha_file
from register_modality import REGISTER
from register_prospective_band import LOCK
from run_innovations import read_json
from spectral_phase_data import load as issued_fields


def table(domain):
    records=read_json(REGISTER if domain=="measured" else LOCK)
    raw=records["original_records" if domain=="measured" else "source_data"]
    out={}
    for row in raw:
        q=row["coordinate_audit"]
        h,w=q["h"],q["w"]
        assert h%32==0 and w%64==0
        vals=q["raw_dx"]*(w//64),q["raw_dy"]*(h//32)
        assert min(vals)>0
        out[row["file"]]=vals
    assert len(out)==16
    return out


def load():
    panels,provenance=issued_fields()
    for domain,p in panels.items():
        spacing=table(domain)
        p.spacing=torch.tensor([spacing[q["file"]] for q in p.rows],device=p.x.device,dtype=p.x.dtype)
        provenance[domain].update(spacing_registration=sha_file(REGISTER if domain=="measured" else LOCK))
    return panels,provenance
