"""Verify the public entry point, finite lead tables and the release's weights and receipts."""
import re
import numpy as np
import pandas as pd
from PIL import Image
from .predict import Predictor
from .mechanisms import snapshot
from .common import *

def verify():
    lock=load(HERE/'protocol/deploy.json');report={};weights={}
    for p in RESULTS.rglob('*.pt'):
        weights[str(p.relative_to(HERE))]=digest(p)
    for task,s in lock.items():
        receipts=pd.read_csv(RESULTS/task/'receipts.csv.gz');n=len(s['arms'])
        assert len(receipts)==n*len(SEEDS)*len(episodes('outer'))*9
        if task=='B':
            assert receipts.groupby(['file','start','k']).h.nunique().eq(1).all()
            assert receipts.groupby(['file','start','k']).b.nunique().eq(1).all()
        positions=pd.read_csv(RESULTS/task/'position.csv').groupby(['domain','arm']).position.nunique()
        assert positions.eq(180).all() and len(positions)==4*n
        if task=='B':
            near=pd.read_csv(RESULTS/task/'lead.csv')
            assert near.groupby(['domain','arm']).lead.nunique().eq(20).all()
        images={}
        for p in (RESULTS/task).glob('*.png'):
            with Image.open(p) as im:assert im.size==(1200,480);images[p.name]=list(im.size)
        assert len(images)==(3 if task=='A' else 6)
        pdfs={}
        for p in (RESULTS/task).glob('*-all-methods.pdf'):
            data=p.read_bytes()
            pages=len(re.findall(rb'/Type\s*/Page\b',data))
            assert pages==3*n and data.rstrip().endswith(b'%%EOF')
            assert set(re.findall(rb'/MediaBox\s*(\[[^\]]+\])',data))=={b'[ 0 0 720 288 ]'}
            pdfs[p.name]=pages
        assert len(pdfs)==(1 if task=='A' else 2)
        blocks=0
        for name in dict.fromkeys([s['primary'],s['examined']]+[n for n,r in s['arms'].items() if r['spec']['family']=='separate']+
                                  (['simple72_adam','patch72_adam'] if task=='B' else ['closed_grad3'])):
            for seed in SEEDS:
                api=Predictor(task,seed,name)
                for r in pd.DataFrame(episodes('outer')).drop_duplicates('domain').to_dict('records'):
                    obs=Observations(r);dt=r['dt'];first=r['issue_time']-19*dt
                    reference=receipts[(receipts.arm==name)&(receipts.seed==seed)&(receipts.file==r['file'])&(receipts.start==r['start'])].sort_values('k')
                    net=api.session.model
                    active=bool(getattr(net,'adapt',False) or getattr(net,'lr',0))
                    reset_hashes=[]
                    def parameters():
                        values=snapshot(net)
                        if hasattr(net,'coef'):values=net.coef
                        if hasattr(net,'readout'):values=net.readout.weights
                        if values is None:return None
                        if isinstance(values,dict):return sha(b''.join(host(v).tobytes() for v in values.values()))
                        return sha(host(values).tobytes())
                    def replay(change):
                        api.reset(host(obs.h),dt,first);zlist=[];hashes=[]
                        reset_hashes.append(parameters())
                        if hasattr(net,'opt'):assert len(net.opt.state)==0
                        for q in reference.itertuples():
                            initial=parameters()
                            b,z=api.predict_block();v=sha(z.tobytes());zlist.append(z);hashes.append(v)
                            if not change or q.k<=2 or task=='A':assert sha(b.tobytes())==q.b and v==q.z
                            assert parameters()==initial
                            if task=='B':
                                y=host(obs.label(q.k))
                                if change and q.k==2:y=y+.005
                                frame=40+20*q.k
                                api.reveal(y,last_frame=frame,observed_through=first+(frame-1)*dt)
                                assert (parameters()!=initial)==(active and q.k<8)
                        assert [sha(z.tobytes()) for z in zlist]==hashes
                        return hashes
                    original=replay(False);modified=replay(True)
                    assert original==replay(False) and original[:3]==modified[:3]
                    assert (original==modified)==(task=='A')
                    assert len(set(reset_hashes))==1
                    blocks+=27
        report[task]=dict(checked_issued_blocks=len(receipts),public_replay_blocks=blocks,images=images,all_method_plot_pages=pdfs)
    save(RESULTS/'weights.json',weights);save(RESULTS/'certification.json',report)
if __name__=='__main__':verify()
