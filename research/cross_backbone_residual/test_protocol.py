import pytest
import torch
from .data import ARMS,BB,configure,predictor,rows,tape_file
from .evaluate import Stream
from .models import Direct,ResidualTS,coefficients
from .train import random_pair

@pytest.fixture(scope="module")
def tape():
    configure()
    return torch.load(tape_file("fit",rows("fit")[0]["file"]))

def test_backbones_replay(tape):
    h=tape["w"][:1].cuda()
    for k in ARMS:
        net=predictor(k)
        assert not any(p.requires_grad for p in net.parameters())
        assert torch.equal(net(h).cpu(),tape["b"][k][:1])

def test_stream_and_missing_memory(tape):
    w=tape["w"][:5].cuda();net=predictor("delta_cnn")
    model=Direct("mem8",.012,42).cuda().eval()
    torch.nn.init.normal_(model.out.weight,std=.02)
    recordings=[]
    model.register_forward_pre_hook(lambda m,args:recordings.append((args[2].clone(),args[3].clone())))
    def prefix(alternate):
        st=Stream(w[:1],"test",net,{"mem":(model,42)})
        assert len(st.past)==0
        carry=[];pred=[]
        for i in range(3):
            out=st.predict();b=out["raw"].clone()
            if i==0:assert torch.equal(out["mem"],b)
            else:
                past,mask=recordings[-1]
                assert mask.sum()==i and not past[:,i:].any()
                for j in range(i):assert torch.equal(past[:,j],carry[-1-j])
            out["raw"].add_(1);assert torch.equal(st.raw,b)
            with pytest.raises(RuntimeError):st.predict()
            y=w[i+1:i+2] if i<2 or not alternate else -w[i+1:i+2]
            r=st.reveal(y);assert torch.equal(r,y-b)
            torch.testing.assert_close(r,(out["mem"]-b)+(y-out["mem"]),atol=1e-7,rtol=1e-5)
            carry.append(r);pred.append(out["mem"])
        return torch.cat(pred)
    assert torch.equal(prefix(False),prefix(True))

def test_joint_vs_clean_sampling(tape):
    h=tape["w"][1:2].cuda();b=tape["b"]["dipred"][1:2].cuda()
    m=(h-tape["b"]["dipred"][:1].cuda())[:,None];mask=torch.ones((1,1),device="cuda",dtype=torch.bool)
    noise=random_pair(h.shape,torch.Generator(device="cuda").manual_seed(47))
    for k in ("joint_ts","clean_ts"):
        ts=ResidualTS(k,Direct("joint",.012,42).cuda(),.012).cuda().eval()
        seen=[]
        ts.net.register_forward_pre_hook(lambda _,args:seen.append((args[0].detach(),args[1].detach(),args[3].detach())))
        ts.draw(h,b,m,mask,noise)
        assert len(seen)==2 and torch.equal(seen[0][1],noise[1])
        for hist,z,t in seen:
            a,s=coefficients(t);clean=m[:,0]/.012
            torch.testing.assert_close(hist,clean if k=="clean_ts" else a*clean+s*noise[0],rtol=0,atol=0)

def test_exact_and_gradient_heads_share_the_same_function(tape):
    from .linear import FOLDER,LinearHead
    h=tape["w"][1:3].cuda();b=tape["b"]["dipred"][1:3].cuda()
    m=(h-tape["b"]["dipred"][:2].cuda())[:,None];mask=torch.ones((2,1),device="cuda",dtype=torch.bool)
    for regression,gradient in [("spatial_r","conv3"),("spatial_state","conv3_state"),("spatial_none","conv3_none")]:
        ck=torch.load(FOLDER/f"dipred-{regression}-0-ridge.pt")
        exact=LinearHead(ck).cuda();adam=Direct(gradient,ck["scale"],42).cuda()
        coef=ck["coef"];channels=(len(coef)-1)//9
        with torch.no_grad():
            adam.conv.weight.zero_()
            adam.conv.weight[:,:channels].copy_(coef[1:].T.reshape(40,channels,3,3))
            adam.conv.bias.copy_(coef[0])
            torch.testing.assert_close(adam(h,b,m,mask),exact(h,b,m,mask),rtol=1e-4,atol=1e-6)
            if regression=="spatial_none":
                assert torch.equal(exact(h,b,-m,mask),exact(h,b,m,mask))

def test_feedback_uses_only_issued_frames():
    from .rollout import forecast
    initial = torch.arange(20.).reshape(1,1,20,1,1)
    class Net:
        def __call__(self, h):
            return h[:,:,-1:] + torch.arange(1,21.).reshape(1,1,20,1,1)
    class Head:
        def __call__(self, h, b, past, mask):
            assert not mask.any() and not past.any()
            return torch.ones_like(b)
    for stride in (1,20):
        out = forecast(initial, Net(), Head(), stride, horizon=40)
        lead = torch.arange(1,41.)
        assert torch.equal(out["raw"].flatten(),19+lead)
        assert torch.equal(out["output_only"].flatten(),20+lead)
        assert torch.equal(out["feedback"].flatten(),20+lead+(lead-1)//stride)
    assert initial.flatten().tolist()==list(range(20))

def test_grouped_issuance_preserves_independent_file_histories(tape):
    from .evaluate import predict_group
    from .linear import FOLDER, LinearHead
    w=tape["w"][:6].cuda()
    net=predictor("dipred")
    head=LinearHead(torch.load(FOLDER/"dipred-spatial_r-0-ridge.pt")).cuda().eval()
    models={"spatial":(head,0)}
    def streams():
        return [Stream(w[j:j+1],str(j),net,models) for j in (0,2)]
    grouped, separate=streams(),streams()
    for i in (0,1,2):
        outputs=predict_group(grouped)
        for j,(g,s) in enumerate(zip(grouped,separate)):
            reference=s.predict()
            assert torch.equal(outputs["raw"][j:j+1],reference["raw"])
            torch.testing.assert_close(outputs["spatial"][j:j+1],reference["spatial"],atol=1e-6,rtol=2e-5)
            y=w[i+2*j+1:i+2*j+2]
            assert torch.equal(s.reveal(y),g.reveal(y))
