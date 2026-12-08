"""Bind coordinates for the development originals used in the matched source experiment."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from acquire_poitiers import sha_file
from fit_horizon_state import save_receipt, verify
from observed_balance import grid
from physical_fields import ROOT
from register_prospective_band import metarows
from reserve_panel import canon
from run_innovations import read_json
from score_components import checked

OUT = ROOT/'source_grids'
REGISTRIES = ('independent_cylinder/modality_registration.json','prospective_full_band/freeze.json',
              'measured_source_transfer/registration.json','expanded_piv/registration.json',
              'strong_mixture_measured_coverage/candidate_coverage/candidate_windows.json',
              'conditional_temporal_coupling/middle_source/registration.json',
              'observed_regime_transfer/coverage/registration.json','released_point_context/registration.json')


def inventory():
    result, pins = {}, {}
    for name in REGISTRIES:
        file = ROOT.parent/name
        pins[name] = sha_file(file)
        for records in read_json(file).values():
            if not isinstance(records,list):
                continue
            for row in records:
                if not isinstance(row,dict) or 'coordinate_audit' not in row:
                    continue
                if row.get('geometry')!='controlled_cylinder':
                    continue
                key=(row['modality'],row['file'])
                if key in result:
                    assert result[key]['coordinate_audit']==row['coordinate_audit']
                result[key]=row
    return result,pins


def issue(files):
    geometry,pins = inventory()
    requested={(m,f) for m in ('real','numerical') for f in files}
    missing=requested-set(geometry)
    for mode in sorted({k[0] for k in missing}):
        # The catalogue reader projects only identifiers, dimensions and timestamps.
        all_meta=metarows('controlled_cylinder',mode)
        for key in sorted(q for q in missing if q[0]==mode):
            row=all_meta[canon(key[1])]
            assert row['file']==key[1]
            geometry[key]=dict(row,coordinate_audit=grid(row))
            print(f'Physical axes verified for {mode} {key[1]}.',flush=True)
    output=[]
    for mode,name in sorted(requested):
        row=geometry[mode,name]
        c=row['coordinate_audit']
        assert c['file']==name and np.isclose(row['dt'],.02,atol=2e-6)
        dx,dy=abs(c['raw_dx']*c['w']/64),abs(c['raw_dy']*c['h']/32)
        output.append(dict(medium=mode,file=name,dx_m=dx,dy_m=dy,t0=row['t0'],base_dt_s=row['dt'],
                           x_sha=c['x_sha'],y_sha=c['y_sha'],time_sha=row['time_sha256'],coordinate_only=True))
    OUT.mkdir(exist_ok=True)
    pd.DataFrame(output).to_csv(OUT/'grids.csv',index=False)
    save_receipt(OUT,'receipt.json',code=sha_file(Path(__file__)),registries=pins,files=len(files),
                 additional_coordinate_reads=len(missing),velocity_values_read=0,confirmation_opened=0)


def source_rows(rows, mode):
    verify(OUT)
    known=checked(OUT,'grids.csv').query('medium==@mode')
    lookup=rows.merge(known,on='file',validate='many_to_one')
    assert len(lookup)==len(rows) and lookup.file.to_list()==rows.file.to_list()
    return lookup


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('files',nargs='+')
    issue(sorted(set(p.parse_args().files)))
