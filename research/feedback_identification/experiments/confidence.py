"""Audit exact issued mixtures against support-only skill and the subsequent observed change."""
import sys,json
from pathlib import Path
import numpy as np
import pandas as pd
study=Path('research/feedback_identification')
sys.path.insert(0,str(study/'eval_protocol'))
from streams import MANIFEST,issues,truth
sys.path.insert(0,str(study/'experiments/frozen'))
from ungated import propagate
def main():
    src=json.loads((study/'experiments/outer-sources.json').read_text())
    models=json.loads((study/'experiments/frozen/reliability/models.json').read_text())
    rows=[];max_error=0
    for stage,group in src.items():
        for r in (r for r in MANIFEST['files'] if r['stage']==stage):
            for s in (42,7,109):
                fn=str(s)+'-'+r['role']+'-'+r['name']+'.f32'
                def read(method):
                    return np.memmap(Path(group[method])/fn,'f4','r').reshape(-1,200,2,2048)
                direct,actual=read('without_B'),read('reliability')
                for k,h,prev,ref,_,_ in issues(r,s):
                    if not k:
                        assert np.array_equal(ref,actual[0])
                        continue
                    earlier,later=np.split(prev,2)
                    z=propagate(h,earlier)[:len(later)]
                    delta=z-z.mean(0); tar=later-later.mean(0)
                    dot=(2*delta*tar-delta**2).mean((0,2),dtype='d')
                    energy=(tar**2).mean((0,2),dtype='d')
                    skill=np.divide(dot,energy,out=np.zeros_like(dot),where=energy>0).clip(0,1)
                    q=ref+skill.astype('f4')[:,None]*(direct[k]-ref)
                    b=np.array(models[str(s)]['weights'])[1,:,None]
                    rebuilt=(ref+b*(q-ref)).astype('f4')
                    maximum=np.abs(rebuilt-actual[k]).max()
                    max_error=max(max_error,maximum)
                    assert maximum<1e-7
                    y=truth(r,k)
                    support_motion=direct[k]-direct[k].mean(0)
                    truth_motion=y-y.mean(0)
                    true_energy=(truth_motion**2).mean((0,2),dtype='d')
                    signed=(2*support_motion*truth_motion-support_motion**2).mean((0,2),dtype='d')
                    net=((ref-y)**2-(actual[k]-y)**2).mean((0,2),dtype='d')
                    for c in range(2):
                        rows.append(dict(stage=stage,domain=r['domain'],file=r['name'],seed=s,k=k,ch=c,
                                         skill=skill[c],mix=b[c,0]*skill[c],next_motion_gain=signed[c],
                                         next_truth_energy=true_energy[c],next_full_gain=net[c]))
    pd.DataFrame(rows).to_csv(study/'experiments/outer/confidence.csv.gz',index=False)
    print(json.dumps(dict(feedback_channel_issues=len(rows),max_mixture_element_error=float(max_error))))
if __name__=='__main__':main()
