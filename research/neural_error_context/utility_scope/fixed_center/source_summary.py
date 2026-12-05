"""Compute equal-file, equal-geometry, equal-source physical MSE and seeded head contrasts."""
from pathlib import Path
import pandas as pd
HERE=Path(__file__).resolve().parent
rows=[]
for path in sorted(HERE.glob('*_1200_windows.csv')):
    mode,seed,*_=path.stem.split('_');d=pd.read_csv(path)
    metrics=['mse','base','first','early','late','dot','energy']
    source=d.groupby(['role','domain','file'])[metrics].mean().groupby(['role','domain']).mean().groupby('role').mean()
    assert len(source)==2
    for name,z in [(k,s) for k,s in source.iterrows()]+[('balanced',source.mean())]:
        rows.append(dict(mode=mode,seed=int(seed),role=name,percent=100*(1-z.mse/z.base),**dict(z)))
out=pd.DataFrame(rows)
out.to_csv(HERE/'source_summary.csv',index=False)
print(out[out.role=='balanced'][['mode','seed','mse','base','percent']].to_string(index=False))
