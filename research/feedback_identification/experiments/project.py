"""Partition issued correction into temporal mean, reference amplitude and its orthogonal complement."""
import sys,json
from pathlib import Path
import numpy as np
import pandas as pd
study=Path('research/feedback_identification')
sys.path.insert(0,str(study/'eval_protocol'))
from streams import issues,truth,MANIFEST
def main(sources):
    records=[]
    for stage,group in sources.items():
        for row in MANIFEST['files']:
            if row['stage']!=stage: continue
            for seed in (42,7,109):
                mapped={name:np.memmap(Path(path)/(str(seed)+'-'+row['role']+'-'+row['name']+'.f32'),'f4','r').reshape(-1,200,2,2048)
                        for name,path in group.items()}
                for k,h,prev,reference,_,_ in issues(row,seed):
                    ref=reference.astype('d');y=truth(row,k).astype('d')
                    e=y-ref;r=ref-ref.mean(0)
                    for name,z in mapped.items():
                        delta=z[k].astype('d')-ref
                        avg=delta.mean(0);dyn=delta-avg
                        scale=(dyn*r).mean((0,2))/np.maximum(np.square(r).mean((0,2)),1e-30)
                        amplitude=r*scale[:,None];remaining=dyn-amplitude
                        total=(2*e*delta-delta**2).mean((0,2))
                        pieces=[]
                        for q in (avg,amplitude,remaining):
                            pieces.append((2*e*q-q**2).mean((0,2)))
                        np.testing.assert_allclose(sum(pieces),total,rtol=1e-8,atol=1e-16)
                        for ch in range(2):
                            records.append(dict(stage=stage,domain=row['domain'],file=row['name'],seed=seed,k=k,ch=ch,
                              method=name,mean_gain=pieces[0][ch],amplitude_gain=pieces[1][ch],
                              orthogonal_gain=pieces[2][ch],total_gain=total[ch],
                              jump=np.mean((z[k,0,ch]-h[-1,ch])**2),truth_jump=np.mean((y[0,ch]-h[-1,ch])**2),
                              ref_jump=np.mean((ref[0,ch]-h[-1,ch])**2)))
    pd.DataFrame(records).to_csv(study/'experiments/outer/projection.csv.gz',index=False)
if __name__=='__main__':
    main(json.loads(Path(sys.argv[1]).read_text()))

