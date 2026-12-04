"""Count the deployed F calls and exercise the new-issue boundary on physical data."""
import torch
from .stream import Stream
from .data import OUT,DEVICE,setup,rows,load,save_json


@torch.no_grad()
def main():
    x,b=[v.to(DEVICE) for v in load(rows("selection")[0])]
    records={}
    for arm in ["DY-M1","IF-single-M1","Simple-M0","DY-M0","Simple-M1"]:
        s=Stream(arm,42)
        s.predict(x[:1],b[:1]);s.reveal(x[1:2])
        if s.net.simple:
            delta,_=s.predict(x[1:2],b[1:2])
        else:
            seen=[];states=[];endpoints=[]
            f=s.net.head.forecaster
            old=f.frame
            def observe(ctx,state,t):
                value=old(ctx,state,t)
                seen.append(int(t.item()));states.append(state);endpoints.append(value)
                return value
            f.frame=observe
            delta,_=s.predict(x[1:2],b[1:2])
            assert seen==([0] if arm.startswith("IF-single") else [0,5,10,15])
            assert not states[0].count_nonzero()
            torch.testing.assert_close(delta[:,:,-1],endpoints[-1]*.02,rtol=0,atol=0)
            records[arm]=dict(leads=list(seen),zero_new_boundary=True,final_endpoint_exact=True)
        p=list(s.pending)
        p[3]=p[3]+.25;p[4]=p[4]+.01
        changed=s.net(*p)
        if arm.endswith("M0"):
            assert torch.equal(changed,delta)
        else:
            assert not torch.equal(changed,delta)
    save_json(OUT/"if-tests.json",records)


if __name__=="__main__":
    setup();main()
