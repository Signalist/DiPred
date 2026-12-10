"""Recover metadata for twelve never-decoded MeshGraphNets test records."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import struct
import sys

import numpy as np

HERE=Path(__file__).resolve().parent
SOURCE=HERE.parent/"cohorts/ntnu"
sys.path.insert(0,str(SOURCE))
from mesh_geometry import static_record,projector,TMP
from mesh_register import masked_crc
from range_zip import bounded

BASE=SOURCE/"mesh_reservation.json"
GEOMETRY=SOURCE/"mesh_geometry.json"
DEST=HERE/"mesh_extension_reservation.json"


def selection(data):
    old={a["record"] for a in data["selected"]}
    ordered=sorted(data["reserved_record_indices"],key=lambda i:hashlib.sha256(f"dipred/prospective-cylinder/1/{i}".encode()).digest())
    keep=set(ordered[:12])
    assert len(old)==8 and len(keep)==12 and not old&keep and len(ordered)==92
    return keep


def segment(spec,first,offset,end,stop):
    meta=spec["object_identity"]
    url=meta["mediaLink"]
    size=int(meta["size"])
    rows=[]
    for i in range(first,end):
        header=bounded(url,offset,12,size)
        length,checksum=struct.unpack("<QI",header)
        assert masked_crc(header[:8])==checksum and 100000<=length<=100000000
        payload=offset+12
        trailer=payload+length
        crc=struct.unpack("<I",bounded(url,trailer,4,size))[0]
        rows.append(dict(record=i,header_offset=offset,payload_offset=payload,payload_bytes=length,
                         publisher_payload_crc32c_masked=crc))
        offset=trailer+4
    assert offset==stop
    return rows


def run(with_geometry):
    spec=json.loads(BASE.read_text())
    select=selection(spec)
    outcome=DEST.read_text() if DEST.exists() else None
    if outcome is not None:
        results=json.loads(outcome)
        assert set(a["record"] for a in results["records"])==select
        return
    known={s["record"]:s["header_offset"] for s in spec["selected"]}
    known.update({0:0,100:int(spec["object_identity"]["size"])})
    anchors=sorted(known)
    slices=[(a,known[a],b,known[b]) for a,b in zip(anchors,anchors[1:]) if any(a<=i<b for i in select)]
    with ThreadPoolExecutor(6) as pool:
        lists=list(pool.map(lambda s:segment(spec,*s),slices))
    out=sorted([r for records in lists for r in records if r["record"] in select],key=lambda r:r["record"])
    for r in out:
        r["anchors"]=[78,521]
        r["cadences"]=[1,2]
    assert len(out)==12
    previous=json.loads(GEOMETRY.read_text())
    roi=previous["roi"]
    if with_geometry:
        with ThreadPoolExecutor(6) as pool:
            geom=list(pool.map(lambda r:static_record(spec,r),out))
        for r,g in zip(out,geom):
            arrays=np.load(TMP/f"meta_{r['record']:03d}.npz")
            assert g["record"]==r["record"]
            try:
                op=projector(arrays["mesh_pos"],arrays["cells"],roi)
            except AssertionError:
                r.update(geometry_pass=False,geometry=g,geometry_rejection="Fixed previously registered ROI fails coverage or reprojection")
                continue
            r.update(geometry_pass=True,geometry=g,
                     projector_sha256_values=hashlib.sha256(op.data.tobytes()+op.indices.tobytes()+op.indptr.tobytes()).hexdigest())
    provenance={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in (BASE,GEOMETRY,Path(__file__))}
    DEST.write_text(json.dumps(dict(records=out,roi=roi,dt=.01,metadata_only=True,old=provenance),indent=2)+"\n")
    print([r["record"] for r in out],flush=True)

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--geometry",action="store_true")
    args=p.parse_args()
    run(args.geometry)
