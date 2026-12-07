"""Verify the cylinder origin and spatial/temporal preprocessing against the prior 40 physical frames."""
from .base import Bases
from predict_prefix import Predictor
from external_data import read_window
from .external import dataset
from .register import ROOT,RESULT,read,save,sha

def main():
    physical,rows=dataset()
    old=read(ROOT/'research/autoresearch_error_context/frozen_eval/data_fresh.json')
    frames={(r['file'],r['origin'],r['rate']):ids for receipt in old for r,ids in zip(receipt['rows'],receipt['frames'])}
    receipts=[]
    for uv,r in zip(physical,rows):
        expected=frames[(r['file'],r['start'],1)]
        found=[sha(frame.contiguous().numpy().tobytes()) for frame in uv[:,:40].transpose(0,1)]
        assert found==expected
        receipts.append(dict(file=r['file'],origin=r['start'],frames=len(found),all_equal=True))
    save(RESULT/'cylinder-prefix-audit.json',receipts)
if __name__=='__main__':main()
