"""Verify physical geometry and express the archived fields in metre-scale bands."""

from pathlib import Path

import numpy as np
import pandas as pd
import torch

from acquire_poitiers import sha_file
from band_geometry import coefficients, dct_matrix
from fit_dictionary import EXPERTS
from issue_released import REGISTER as NUMERIC
from run_innovations import read_json
from score_components import checked

ROOT = Path(__file__).resolve().parent
MEASURED = ROOT.parent/'independent_cylinder/modality_registration.json'
KEYS = ['file','group','boundary','rate','fold']
SCOPES = ('measured_original','original_endpoints')
BANDS = ('above_16cm','8_to_16cm','4_to_8cm','below_4cm')


def geometry():
    panel = checked(EXPERTS,'physical_leads.csv.gz').query('arm=="expert_aligned" and checkpoint==480 and lead==1')
    records, features = {}, []
    for (scope, file, index) in ((SCOPES[0],MEASURED,'original_records'),(SCOPES[1],NUMERIC,'cases')):
        r = read_json(file)
        reference = panel[panel.scope.eq(scope)]
        for row in r[index]:
            coordinate = row['coordinate_audit']
            height,width = row['dims'][1:]
            assert (height,width)==(coordinate['h'],coordinate['w']) and coordinate['file']==row['file']
            assert row['regular'] and np.isclose(row['raw_dt']*row['stride'],.02,rtol=0,atol=2e-6)
            assert height % 32 == width % 64 == 0
            raw = coordinate['raw_dx'],coordinate['raw_dy']
            dx,dy = abs(raw[0]*width/64),abs(raw[1]*height/32)
            assert min(dx,dy)>0
            features.append(dict(scope=scope,file=row['file'],dx_m=dx,dy_m=dy,raw_height=height,raw_width=width,
                t0=row['t0'],raw_dt_s=row['raw_dt'],stride=row['stride'],base_dt_s=row['dt'],x_sha=coordinate['x_sha'],
                y_sha=coordinate['y_sha'],time_sha=row['time_sha256']))
        pieces = pd.DataFrame(features).query('scope==@scope')
        assert set(reference.file)==set(pieces.file) and len(pieces)==16
        records[scope] = reference[[*KEYS,'actual_dt_s']].merge(pieces,on='file',validate='many_to_one')
        records[scope]['observation_end_s'] = records[scope].t0+records[scope].base_dt_s*records[scope].boundary
    a,b = records.values()
    paired = a.merge(b,on=KEYS,suffixes=('_piv','_cfd'),validate='one_to_one')
    assert len(paired)==len(a)==len(b)==64
    np.testing.assert_allclose(paired.actual_dt_s_piv, paired.actual_dt_s_cfd, atol=1e-9)
    np.testing.assert_allclose(paired.observation_end_s_piv, paired.observation_end_s_cfd, rtol=0,atol=2e-5)
    return records,paired,dict(measured=sha_file(MEASURED),numerical=sha_file(NUMERIC),experts=sha_file(EXPERTS/'receipt.json'))


def masks(rows, like):
    h,w=like.shape[-2:]
    dx=like.new_tensor(rows.dx_m.to_numpy())[:,None,None]
    dy=like.new_tensor(rows.dy_m.to_numpy())[:,None,None]
    fy=torch.arange(h,device=like.device,dtype=like.dtype)[None,:,None]/(2*h*dy)
    fx=torch.arange(w,device=like.device,dtype=like.dtype)[None,None,:]/(2*w*dx)
    f=(fx.square()+fy.square()).sqrt()
    intervals=((0,1/.16),(1/.16,1/.08),(1/.08,1/.04),(1/.04,float('inf')))
    parts={tag:(f>=low)&(f<high) for tag,(low,high) in zip(BANDS,intervals)}
    assert torch.equal(sum(m.int() for m in parts.values()),torch.ones_like(f,dtype=torch.int))
    assert all(m.flatten(1).sum(1).min()>0 for m in parts.values())
    return parts


def lowpass(x, selected):
    # Each input uses its own measured effective grid spacing. All velocity data stay in SI units.
    h,w=x.shape[-2:]
    bases=[dct_matrix(k,x.device,x.dtype) for k in (h,w)]
    return bases[0].T @ (coefficients(x)*selected[:,None,None]) @ bases[1]
