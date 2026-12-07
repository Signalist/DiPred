"""Run both deployed models using only a physical example already present in Git."""
import json
import numpy as np
from ..paths import ROOT, sha
from ..predict import Predictor


def main():
    folder=ROOT/'research/output_calibration/results/example'
    with np.load(folder/'conditions.npz') as data:
        h=data['H'];previous_issue,current_issue=data['clock'][0]
    dt=float(current_issue-previous_issue)/200;t0=float(current_issue)-19*dt
    results={}
    for task in ('A','B'):
        model=Predictor(task)
        model.reset(h,dt,t0)
        archive=[]
        for k in range(9):
            _,z=model.predict_block()
            archive.append(z)
            if task=='B':
                with np.load(folder/'reveal.npz') as data:
                    mature=data['Y'][:,k].copy()
                frame=40+20*k
                model.reveal(mature,last_frame=frame,observed_through=t0+(frame-1)*dt)
        results[task]=dict(arm=model.arm,blocks=len(archive),
                           issued_sha256=sha(np.stack(archive).tobytes()))
    print(json.dumps(results))


if __name__=='__main__':main()
