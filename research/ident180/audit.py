"""Verify availability and reuse the parent causal contract without changing its result file."""
import sys,tarfile
from .common import *
from research.protocol180.eval_protocol import audit
from research.transfer180.predict import Predictor
def run():
    local=load(PARENT/'results/local-bundle.json')
    p=SOURCE/'.cache/transfer180-release'/local['file'];assert digest(p)==local['sha256']
    weights=load(PARENT/'results/weights.json')
    with tarfile.open(p) as tar:
        for item in tar:
            key=str(Path(item.name).relative_to('research/transfer180'))
            assert sha(tar.extractfile(item).read())==weights[key]==digest(PARENT/key)
        assert len(tar.getmembers())==len(weights)
    registry=load(ROOT/'research/protocol180/eval_protocol/episodes.json')
    from research.protocol180.paths import CACHE as obs_cache
    for r in registry:
        d=obs_cache/'observations'/r['initial'];assert d.is_dir()
        assert sha(np.load(d/'initial.npy').tobytes())==r['initial']
        assert all(digest(d/('y%d.npy'%k))==v for k,v in enumerate(load(d/'hashes.json')))
    old=audit.PROTOCOL;audit.PROTOCOL=CACHE/'sample-audit'
    try:audit.run()
    finally:audit.PROTOCOL=old
    replay={}
    r=episodes('dev')[0];o=Observations(r)
    for task in 'AB':
        ref=REF[task];api=Predictor(task,42);api.reset(host(o.h),r['dt'],r['issue_time']-19*r['dt'])
        f=SOURCE/'.cache/transfer180-work/.cache/transfer180/baselines'/task/ref/'42/dev/receipts.csv.gz'
        receipts=pd.read_csv(f).iloc[:9]
        for k,t in enumerate(receipts.itertuples()):
            b,z=api.predict_block();assert t.file==r['file'] and sha(b.tobytes())==t.b and sha(z.tobytes())==t.z
            if task=='B':api.reveal(host(o.label(k)),last_frame=40+20*k,observed_through=r['issue_time']+(20*k+20)*r['dt'])
        replay[task]=9
    save(RESULTS/'audit.json',dict(origin=ORIGIN,hashes=source_hash(),weight_count=len(weights),bundle=local,
         observation_episodes=len(registry),upstream=load(PARENT/'results/upstream.json'),replay=replay,clock=load(CACHE/'sample-audit/causal-audit.json')))
if __name__=='__main__':run()
