"""Recompute the earlier one-frame Direct comparison from its recorded physical predictions' scores."""
import pandas as pd
import numpy as np
from .analyze import pair
from .train import PRIOR,OUT


def main():
    output=[]
    for role in ('selection','assessment'):
        parts=[]
        for t in pd.read_csv(PRIOR/'frame'/(role+'-raw.csv.gz'),chunksize=80000):
            parts.append(t[t.arm.isin(['Native','FrameDirect@closed','FrameDirect@open'])])
        frame=pd.concat(parts)
        assert frame.lead.nunique()==200 and np.isfinite(frame.mse).all()
        traj=frame.groupby(['arm','file','seed'],as_index=False).mse.mean()
        intervals=pair(traj,['Native'])
        values=traj.groupby('arm').mse.mean()
        endpoint=frame[frame.lead==200].groupby('arm').mse.mean()
        for arm in values.index:
            info=intervals[intervals.arm==arm]
            output.append(dict(role=role,arm=arm,physical_mse=values[arm],last=endpoint[arm],
                gain=info.gain.iloc[0] if len(info) else 0.,lo=info.lo.iloc[0] if len(info) else 0.,
                hi=info.hi.iloc[0] if len(info) else 0.))
    pd.DataFrame(output).to_csv(OUT/'prior-single-frame-recheck.csv',index=False)


if __name__=='__main__':
    main()
