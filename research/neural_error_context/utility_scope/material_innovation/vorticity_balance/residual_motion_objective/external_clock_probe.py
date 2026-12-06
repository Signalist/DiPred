"""Request only frame 0..19 for one known public Re 2520 recording."""

import json
from pathlib import Path

import numpy as np
import requests

from probe_observed import (DIAMETER_M, FPS, HERE as EXTERNAL, SOURCE_DIAMETER_M,
                            VISCOSITY, metadata, read_observed, sha)

HERE=Path(__file__).resolve().parent
SOURCE="https://www.nature.com/articles/s41597-026-07368-z"
RECORD="https://data.caltech.edu/records/g2z1f-nex65"


def main():
    registry=EXTERNAL/"caltech_metadata.json"
    source=json.loads(registry.read_text())
    key="Re_2520.h5"
    entry=source["readouts"][key]
    dt=1/FPS[key]
    report=dict(file=key,study=SOURCE,archive=RECORD,frame_rate_hz=FPS[key],
                reported_body_group=2,sequence=0,requested_frames=list(range(20)),
                nondimensional_cadence_reported=.17,source_clock_codes=[.02,.04],
                external_interval_seconds=dt,source_equivalent_seconds=dt*(SOURCE_DIAMETER_M/DIAMETER_M)**2,
                original_recording_split_unverified=True,
                notebook_bound_by_existing_preflight=True,archive_inventory=sha(registry.read_bytes()),
                source_seconds_outside_trained_rates=True,project_confirmation_files_opened=0,
                external_future_frames_requested=0,external_forecasts_issued=0)
    try:
        fields=metadata(entry)
        with requests.Session() as session:
            u,info_u=read_observed(session,entry,fields["u_x"],0)
            v,info_v=read_observed(session,entry,fields["u_y"],0)
        speed=float(u[:,84:89,0:40].mean())
        report.update(status="past_only_observation_verified",observed_u=info_u,observed_v=info_v,
                      reynolds=speed*DIAMETER_M/VISCOSITY,advective_interval=speed*dt/DIAMETER_M,
                      u_rms=float(np.sqrt(np.mean(u*u))),v_rms=float(np.sqrt(np.mean(v*v))))
    except (requests.exceptions.RequestException,OSError) as e:
        report.update(status="publisher_clock_verified_observed_range_unavailable",
                      error_type=type(e).__name__,detail=str(e)[:360])
    (HERE/"external_clock_receipt.json").write_text(json.dumps(report,ensure_ascii=False,indent=2,sort_keys=True)+"\n")
    print(report["status"],round(report["source_equivalent_seconds"],6),flush=True)


if __name__=="__main__":
    main()
