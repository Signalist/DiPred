"""Supplementary conventional residual and explicit subspace controls, frozen on source only."""
import json
from lock import HERE,load_tag
if __name__=='__main__':
    d=json.loads((HERE/'first_freeze.json').read_text());first=d['models'];keep={k:first[k] for k in first if first[k]['arm'] in ('signed','generic','raw','xonly','blend')}
    for mix in ['original','mixed']:
        for arm in ['plain_q','plain_s','orthogonal']:
            tag=f'{mix}_{arm}_42_1500';keep[tag]=load_tag(tag)[1]
    d['models']=keep;p=HERE/'controls_freeze.json'
    if p.exists() and json.loads(p.read_text())!=d:raise ValueError('control freeze drift')
    p.write_text(json.dumps(d,indent=2)+'\n')
