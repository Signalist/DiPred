"""Probe two predetermined 20-frame past slices per public measured cylinder file."""

import json
from pathlib import Path

import h5py
import numpy as np
import requests

from inspect_caltech import FILES, HERE, RECORD, SITE, HeaderReader, sha

DIAMETER_M = 0.009525
VISCOSITY = 1.0e-6
SOURCE_DIAMETER_M = 0.030
FPS = {"Re_1890.h5":120,"Re_2520.h5":160}
DOWNSAMPLED_FRAMES = 20
NOTEBOOK = f"{SITE}/records/{RECORD}/files/load_and_process_data.ipynb"
NOTEBOOK_SHA256 = "98674b96fa7c1a404b110192e66d7e862d8106e531d7dee7f0d9c2f12ebd137e"


def metadata(file):
    with HeaderReader(file["public_url"],file["size"]) as reader, h5py.File(reader,"r") as hdf:
        return {k:{"offset":hdf[k].id.get_offset(),"shape":tuple(hdf[k].shape),"dtype":hdf[k].dtype.str}
                for k in ("u_x","u_y") if hdf[k].chunks is None and hdf[k].compression is None}


def read_observed(session, entry, field, sequence):
    n,t,h,w=field["shape"]
    assert 0<=sequence<n and 20<=t and t==100 and field["offset"] is not None
    dtype=np.dtype(field["dtype"])
    frame_bytes=h*w*dtype.itemsize
    begin=field["offset"] + sequence*t*frame_bytes
    span=frame_bytes*DOWNSAMPLED_FRAMES
    finish=begin+span-1
    headers={"Range":f"bytes={begin}-{finish}","Accept-Encoding":"identity"}
    with session.get(entry["public_url"],headers=headers,timeout=(8,30),stream=True) as r:
        expected=f"bytes {begin}-{finish}/{entry['size']}"
        if r.status_code!=206 or r.headers.get("content-range")!=expected:
            raise OSError(f"unexpected observed byte response: {r.status_code}")
        raw=r.raw.read(span)
    if len(raw)!=span:
        raise OSError("incomplete observed velocity byte range")
    z=np.frombuffer(raw,dtype=dtype).reshape(DOWNSAMPLED_FRAMES,h,w)
    assert np.isfinite(z).all()
    return z,dict(sha256=sha(raw),bytes=len(raw),byte_range=[begin,finish])


def attempt(read, *args):
    for tries in range(4):
        try:
            return read(*args)
        except (requests.exceptions.ConnectionError, requests.exceptions.Timeout) as error:
            if tries==3:
                raise OSError("external connection failed after four attempts") from None
            print("Retrying a transient external connection",type(error).__name__,flush=True)


def main():
    registry=HERE/"caltech_metadata.json"
    manifest=json.loads(registry.read_text())
    # Read the publisher's documented frame rates without executing its notebook.
    response=attempt(lambda:requests.get(NOTEBOOK,timeout=(12,20)))
    if not response.ok or sha(response.content)!=NOTEBOOK_SHA256:
        raise OSError("publisher notebook identity changed")
    cases=[]
    with requests.Session() as session:
        for name in FILES:
            entry=manifest["readouts"][name]
            fields=attempt(metadata,entry)
            assert set(fields)=={"u_x","u_y"}
            assert fields["u_x"]["shape"]==fields["u_y"]["shape"]
            n=fields["u_x"]["shape"][0]
            for index in (0,n-1):
                u,i=attempt(read_observed,session,entry,fields["u_x"],index)
                v,j=attempt(read_observed,session,entry,fields["u_y"],index)
                # This upstream strip is the index interval used by the publisher's calibration notebook.
                flow=float(u[:,84:89,0:40].mean())
                dt=1/FPS[name]
                re=flow*DIAMETER_M/VISCOSITY
                clock=flow*dt/DIAMETER_M
                source_dt=clock*SOURCE_DIAMETER_M**2/(re*VISCOSITY)
                cases.append(dict(file=name,sequence=index,observed_frames=list(range(20)),velocity_units="m/s",
                                  u_x=i,u_y=j,upstream_strip_mean_m_s=flow,observed_reynolds_estimate=re,
                                  measured_frame_interval_seconds=dt,observed_advective_interval=clock,
                                  equivalent_dt_at_source_diameter_seconds=source_dt,
                                  u_rms_m_s=float(np.sqrt(np.mean(u*u))),v_rms_m_s=float(np.sqrt(np.mean(v*v)))))
                print(name,index,"estimated Re",round(re,1),"advective interval",round(clock,4),
                      "equivalent clock at source diameter",round(source_dt,5),flush=True)
    record=dict(code=sha(Path(__file__).read_bytes()),source_headers=sha(registry.read_bytes()),
                publisher_notebook=NOTEBOOK,publisher_notebook_sha256=NOTEBOOK_SHA256,
                source_and_external_diameter_m=[SOURCE_DIAMETER_M,DIAMETER_M],
                acquisition_settings=[0.02,0.04],observed_cases=cases,future_frames_requested=0,
                project_confirmation_files_opened=0,forecasts_issued=0,scores=0)
    (HERE/"observed_preflight.json").write_text(json.dumps(record,indent=2,sort_keys=True)+"\n")
    print("Done",len(cases),"past-only measured input probes",flush=True)


if __name__=="__main__":
    main()
