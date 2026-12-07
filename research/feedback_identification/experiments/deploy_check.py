"""Replay multiple complete streams through the deployable API, including invalid transitions."""
import sys,json
from pathlib import Path
import numpy as np
root=Path('research/feedback_identification')
sys.path.insert(0,str(root.resolve().parents[1]))
sys.path.insert(0,str(root/'eval_protocol'))
from streams import issues,truth,MANIFEST
from research.feedback_identification.predict import FeedbackCorrector

def blocked(v):
    return v.reshape(1,10,20,2,32,64).transpose(0,1,3,2,4,5).copy()

def rejected(method,*args):
    try:
        method(*args)
    except ValueError:
        return
    raise AssertionError('invalid transition accepted')

def main():
    result=json.loads((root/'experiments/frozen.json').read_text())
    dest=Path(result['arms']['reliability']['explore'])
    checks=0
    for domain in ('historical','cylinder','controlled_cylinder'):
        r=next(r for r in MANIFEST['files'] if r['stage']=='explore' and r['domain']==domain)
        for seed in (42,7,109):
            model=FeedbackCorrector(seed)
            for k,h,prev,ref,rec,_ in issues(r,seed):
                H=h.transpose(1,0,2).reshape(1,2,20,32,64)
                F=blocked(ref)
                out=model.issue(H,F,rec.issue)
                archive=np.memmap(dest/(str(seed)+'-'+r['role']+'-'+r['name']+'.f32'),'f4','r').reshape(-1,200,2,2048)
                assert np.array_equal(out,blocked(archive[k]))
                rejected(model.issue,H,F,rec.issue)
                y=blocked(truth(r,k))
                rejected(model.reveal,y,rec.issue)
                rejected(model.reveal,y[:,:1],rec.issue+4)
                model.reveal(y,rec.issue+4);checks+=1
    print(json.dumps(dict(issued_fields_bitwise_equal=checks,invalid_transitions_rejected=3*checks)))
if __name__=='__main__':main()
