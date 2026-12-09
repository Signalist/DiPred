"""Independently time and verify the shared training banks, reporting each bank once."""
from .common import *
from . import bfit
from research.transfer180.baseline import bank as field_bank
def profile():
    out=[]
    for seed in SEEDS:
        for stage in ('train','inner'):
            expected=bfit.bank(seed,stage);setup(seed);started=tick();torch.cuda.reset_peak_memory_stats()
            canonical=bfit.CACHE
            try:
                import tempfile
                with tempfile.TemporaryDirectory(dir=str(CACHE)) as directory:
                    bfit.CACHE=Path(directory)
                    actual=bfit.bank(seed,stage)
                    seconds=tick()-started
                    assert all(torch.equal(actual[k],v) for k,v in expected.items())
            finally:bfit.CACHE=canonical
            out.append(dict(task='B',stage=stage,seed=seed,seconds=seconds,native_calls=9*len(rows(stage)),
                peak_mib=torch.cuda.max_memory_allocated()/2**20,verification='all stored Gram/response tensors bitwise equal'))
    for stage in ('train','inner'):
        setup(42);started=tick();torch.cuda.reset_peak_memory_stats();data,n=field_bank('A',stage);seconds=tick()-started
        assert n==9*len(rows(stage))
        out.append(dict(task='A',stage=stage,seed=None,seconds=seconds,native_calls=n,
            peak_mib=torch.cuda.max_memory_allocated()/2**20,verification='identical deterministic teacher shared by fit seeds'))
        del data
    pd.DataFrame(out).to_csv(CACHE/'shared-training-costs.csv',index=False)
if __name__=='__main__':profile()
