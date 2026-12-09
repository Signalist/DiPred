"""Audit real-data eligibility and compare velocity payloads of the documented duplicate."""
import ctypes as C
import ctypes.util
from .common import *

def physical(path):
    core=C.CDLL(ctypes.util.find_library('hdf5_serial'))
    high=C.CDLL(ctypes.util.find_library('hdf5_serial_hl'))
    hid=C.c_longlong
    core.H5Fopen.argtypes=[C.c_char_p,C.c_uint,hid];core.H5Fopen.restype=hid
    core.H5Fclose.argtypes=[hid]
    high.H5LTget_dataset_ndims.argtypes=[hid,C.c_char_p,C.POINTER(C.c_int)]
    high.H5LTget_dataset_info.argtypes=[hid,C.c_char_p,C.POINTER(C.c_ulonglong),C.POINTER(C.c_int),C.POINTER(C.c_size_t)]
    high.H5LTread_dataset_double.argtypes=[hid,C.c_char_p,C.POINTER(C.c_double)]
    fid=core.H5Fopen(os.fsencode(path),0,0);assert fid>=0;result={}
    try:
        for key in (b'u',b'v'):
            rank=C.c_int();assert high.H5LTget_dataset_ndims(fid,key,C.byref(rank))==0
            dims=(C.c_ulonglong*rank.value)();kind=C.c_int();width=C.c_size_t()
            assert high.H5LTget_dataset_info(fid,key,dims,C.byref(kind),C.byref(width))==0
            v=np.empty(tuple(dims),dtype='float64')
            assert high.H5LTread_dataset_double(fid,key,v.ctypes.data_as(C.POINTER(C.c_double)))==0
            result[key.decode()]=dict(shape=list(v.shape),first200_float64=sha(v[:200].tobytes()),all_float64=sha(v.tobytes()))
    finally:core.H5Fclose(fid)
    return result
def check():
    u=pd.read_csv(ROOT/'Corrector-no-gt/complement/results/prior_workspace_usage.csv')
    roster=pd.DataFrame(load(ROOT/'research/window_transfer/results/panels.json')['inventory'])
    cols=['original_stationary_backbone_train','normalization_all_frames','risk_training_windows','validation','calibration','evaluated']
    report={}
    for domain in ('cylinder','controlled_cylinder'):
        g=u[(u.domain==domain)&(u.kind=='real')].set_index('file')
        assert set(roster[roster.domain==domain].file)==set(g.index)
        roles=g[cols].fillna(0).astype(bool)
        report[domain]=dict(records=len(g),records_with_prior_role=int(roles.any(axis=1).sum()),per_role={k:int(v) for k,v in roles.sum().items()})
    raw=SOURCE.parents[1]/'OLD/REALPDE/realpdebench-competition/data/train_real'
    fields={n:physical(raw/n) for n in ('7575_0.h5','6300_0.h5')}
    assert fields['7575_0.h5']==fields['6300_0.h5']
    save(CACHE/'real-usage.json',dict(cylinder_sources=report,historical_duplicate=fields))
if __name__=='__main__':check()
