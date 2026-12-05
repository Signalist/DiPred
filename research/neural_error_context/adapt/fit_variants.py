import argparse,json
import numpy as np
import pandas as pd
import torch
import adapt_train as t
from adapt_model import path,support
from motion import restore_motion
from fit_biv import setup
from process import Process
from fit_state import device
from transformed_references import LOCAL
from state_data import file_hash

def variant(tr,ind):
    desc=json.loads((t.STUDY/'variant_cache.json').read_text())
    q=torch.empty_like(tr['nom'][1])
    for name,r in enumerate(desc['records']):
        where=np.where(ind==name)[0]
        if len(where):
            file=LOCAL/r['file'];assert file_hash(file)==r['sha256']
            raw=torch.load(file,map_location='cpu');q[where]=raw[where].cuda()
    law=restore_motion();values=[]
    with torch.inference_mode():
        for i in range(0,len(q),8):
            x=tr['x'][i:i+8];m,s,w,di=support(law,x)
            values.append(path(law,x,q[i:i+8],s,w).half())
    return [torch.cat(values),q,q]

def hidden(p):
    for view in ('nom','stress'):p[view][-1]=p[view][1]

def helper(p):
    return [a.float() for a in p]

@torch.no_grad()
def score(tr,arms,ind):
    vals=variant(tr,ind);out=[]
    for nm in arms:
        ck=torch.load(t.ROOT/f'a_process_42{nm}.pt');m=Process('process').cuda().eval();m.load_state_dict(ck['weights'])
        for i in range(0,len(ind),8):
            sl=slice(i,i+8);p=helper([z[sl] for z in [*tr['common'],*vals]]);z,_,_=m(p);y=tr['y'][sl]
            ms=lambda xx:(xx-y).square().flatten(1).mean(1)
            for j,r in enumerate(tr['rows'][sl]):
                out.append(dict(**r,model=nm,mse=float(ms(z)[j]),h=float(ms(p[3])[j]),q=float(ms(p[7])[j])))
    d=pd.DataFrame(out);d.to_csv(t.ROOT/'held_gain_windows.csv.gz',index=False)
    print(d.groupby(['model','file'])[['mse','h','q']].mean().groupby('model').mean().to_string(),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--steps',type=int,default=1800);a=p.parse_args();device();setup()
    tr=t.prepare('fit');va=t.prepare('source_selection');hidden(tr);hidden(va);t.Calibrator=Process
    t.fit('process',42,a.steps,tr,va,'_biv_hide')
    ii=np.random.default_rng(78491).choice([0,2],size=len(tr['rows']))
    tr['stress']=variant(tr,ii)
    t.fit('process',42,a.steps,tr,va,'_biv_natural')
    score(tr,['_biv_hide','_biv_natural'],np.full(len(ii),1))
