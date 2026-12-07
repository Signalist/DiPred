"""Exercise the real native and both clocks, including intervention and archive immutability."""
import torch
from .engine import *
from ..models import Zero
from ..session import SHAPE

class Perturb(Zero):
    def delta(self,h,b,anchor,state,k):
        return b*.012+state*.001

def must_fail(f,*args,**kw):
    try:f(*args,**kw)
    except (ValueError,RuntimeError):return
    raise AssertionError('invalid transition accepted')

def weights(native):
    return sha(b''.join(host(p).tobytes() for p in native.state_dict().values()))

def run():
    setup(42);native=Native();before=weights(native)
    r=episodes('train')[0];obs=Observations(r);dt=r['dt'];h=obs.h
    truth=[obs.label(k) for k in range(9)]
    changed=[v.clone() for v in truth];changed[2]+=.007
    sessions={t:Session(t,native,Perturb()) for t in ('A','B')}
    def issue(task,labels,wb=True):
        s=sessions[task];s.writeback=wb;s.reset(h,dt)
        assert s.k==0 and s.E is s.R is s.pending is None and not s.state.any()
        fields=[];ids=[];count=native.calls;conditions=[]
        for i in range(9):
            conditions.append(sha(host(s.h).tobytes()))
            b,z=s.predict_block();fields.append((b,z));ids.append(sha(host(z).tobytes()))
            last=40+20*i;meta=dict(last_frame=last,observed_through=(last-1)*dt)
            if task=='A':
                must_fail(s.reveal,labels[i],**meta)
            else:
                must_fail(s.predict_block)
                must_fail(s.reveal,labels[i][:,:,:19],**meta)
                must_fail(s.reveal,labels[i],last_frame=last,observed_through=(last-2)*dt)
                must_fail(s.reveal,labels[i],last_frame=last+20,observed_through=(last-1)*dt)
                s.reveal(labels[i],**meta)
                assert torch.equal(s.R,labels[i]-b) and torch.equal(s.E,labels[i]-z)
                must_fail(s.reveal,labels[i],**meta)
        must_fail(s.predict_block)
        assert ids==[sha(host(z).tobytes()) for b,z in fields]
        assert native.calls-count==9 and len(ids)*20==180
        for i in range(1,9):
            expected=labels[i-1] if task=='B' else fields[i-1][int(wb)]
            assert conditions[i]==sha(host(expected).tobytes())
        return ids,conditions
    a,ac=issue('A',truth);a2,_=issue('A',changed);aopen,oc=issue('A',truth,False)
    b,bc=issue('B',truth);b2,bc2=issue('B',changed)
    assert a==a2 and ac[1]!=oc[1] and a[1]!=aopen[1]
    assert b[:3]==b2[:3] and bc[3]!=bc2[3] and b[3]!=b2[3]
    assert weights(native)==before
    meta=native.provenance()
    assert meta['checkpoint_sha256']=='834260c9838b058d3e415b1efbd3fa19f7998884a36e46d14d62b10ed3ad8cfe'
    save(PROTOCOL/'causal-audit.json',dict(episodes=5,blocks=native.calls,device_state_sha=before,native=meta,
        unchanged_A=a==a2,unchanged_B_before_reveal=b[:3]==b2[:3],changed_next_B=b[3]!=b2[3],
        A_first_writeback_changed=ac[1]!=oc[1],clocks='shape, order, maturity, duplicate, outstanding, terminal checked',
        archive='returned tensors preserved over nine real calls',cross_episode_reset=True,
        cache='no runtime backbone forecast cache; replay states only within offline fit',
        through_native_gradient=False))
if __name__=='__main__':run()
