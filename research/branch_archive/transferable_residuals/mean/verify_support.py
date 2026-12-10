"""Perturb actual targets and verify a candidate's own loss weight is invariant."""
import json
import numpy as np
from mean_model import HERE,torch
from cross_moments import scaled,compute
from common import load
from fit_state import device
def main():
    device()
    d=load('fit')
    mask=np.array([r['file']==d['rows'][0]['file'] for r in d['rows']])
    z,s,a,rows=scaled(d,mask)
    wp,_=compute((z,s,a,rows),'cf_var')
    changed=a.clone()
    changed[0]=10+changed[0]*2
    wq,info=compute((z,s,changed,rows),'cf_var')
    own=float((wp[0]-wq[0]).abs().max())
    other=float((wp[-1]-wq[-1]).abs().mean())
    assert own==0 and other>0
    (HERE/'crossfit_target_test.json').write_text(json.dumps(dict(own_weight_change=own,other_donor_weight_change=other,**info),indent=2)+'\n')
if __name__=='__main__':main()
