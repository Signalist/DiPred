"""Reissue all sealed arms with the native deployment and verify physical causal hashes."""
from .predict import Predictor
from .common import *
from PIL import Image
import re

def check():
    lock=load(HERE/'protocol/seal.json');out={}
    timings=[]
    for task in 'AB':
        n=0;causal=0
        for stage in ('outer','numerical'):
            d=RESULTS/stage/task;trace=pd.read_csv(d/'receipts.csv.gz')
            expected=len(lock['arms'][task])*len(rows(stage))*len(SEEDS)*9
            assert len(trace)==expected
            assert trace.groupby(['file','start','k']).h.nunique().eq(1).all()
            assert trace.groupby(['file','start','k']).b.nunique().eq(1).all()
            assert np.array_equal(trace.labels_before,20*trace.k if task=='B' else np.zeros(len(trace)))
            for axis,count in ([('position',180),('lead',20)] if task=='B' else [('position',180)]):
                x=pd.read_csv(d/(axis+'.csv'));assert x.groupby(['domain','arm'])[axis].nunique().eq(count).all()
                for suffix in ('mse','vs-native','vs-'+REF[task]):
                    with Image.open(d/(axis+'-'+suffix+'.png')) as im:assert im.size==(1200,480)
                pdf=(d/(axis+'-all.pdf')).read_bytes()
                assert len(re.findall(rb'/Type\s*/Page\b',pdf))==3*len(lock['arms'][task])
            for name in lock['arms'][task]:
                for seed in SEEDS:
                    index=SEEDS.index(seed);panel=rows(stage)
                    domains=[d for d in DOMAINS if any(r['domain']==d for r in panel)]
                    domain=domains[index%len(domains)]
                    options=[r for r in panel if r['domain']==domain]
                    row=options[index%len(options)];o=observe(row)
                    dt=row['dt'];t0=row['issue_time']-19*dt;api=Predictor(task,seed,name)
                    torch.cuda.reset_peak_memory_stats()
                    reference=trace[(trace.arm==name)&(trace.seed==seed)&(trace.file==row['file'])&(trace.start==row['start'])].sort_values('k')
                    assert len(reference)==9
                    update_times=[];issue_times=[]
                    if task=='B':
                        original_update=api.session.model.update
                        def clocked(*args):
                            start=tick();original_update(*args);update_times.append(1000*(tick()-start))
                        api.session.model.update=clocked
                    def play(alter):
                        keep=[];checks=[];api.reset(host(o.h),dt,t0)
                        assert api.state()['issued']==0 and not api.state()['reveal_pending']
                        for v in reference.itertuples():
                            start=tick();b,z=api.predict_block();issue_times.append(1000*(tick()-start));finger=sha(z.tobytes());keep.append(z);checks.append(finger)
                            if not alter or v.k<=2:assert finger==v.z and sha(b.tobytes())==v.b
                            if task=='B':
                                y=host(o.label(v.k));frame=40+20*v.k
                                if alter and v.k==2:y=y+.003
                                api.reveal(y,last_frame=frame,observed_through=t0+(frame-1)*dt)
                        assert checks==[sha(z.tobytes()) for z in keep]
                        return checks
                    first=play(False);n+=9
                    assert len(update_times)==(8 if task=='B' else 0)
                    timings.append(dict(task=task,panel=stage,arm=name,seed=seed,file=row['file'],native=9,
                        issue_ms=np.mean(issue_times),estimate_ms=np.mean(update_times) if update_times else 0.,
                        mature_update_calls=len(update_times),peak_mib=torch.cuda.max_memory_allocated()/2**20))
                    if name in {REF[task],lock['examined'][task]}:
                        alt=play(True);assert first[:3]==alt[:3] and (first==alt)==(task=='A')
                        assert play(False)==first;causal+=18
            physical=pd.read_csv(d/'trajectory-seed.csv.gz')
            if task=='A':
                raw=physical.pivot(index=['file','seed'],columns='arm',values='raw')
                assert float((raw.max(1)-raw.min(1)).abs().max())<1e-14
        out[task]=dict(native_api_replay_blocks=n,additional_counterfactual_and_reset=causal)
    pd.DataFrame(timings).to_csv(RESULTS/'live-costs.csv',index=False)
    save(RESULTS/'certification.json',out)
if __name__=='__main__':check()
