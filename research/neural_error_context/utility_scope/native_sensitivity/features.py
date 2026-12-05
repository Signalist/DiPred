"""Tile statistics of legal physical indicators and adjoints; future flow enters only target statistics."""
import torch
from issue_matched import MatchedAffineIssue

def tiles(a):
    # [N,C,T,32,64] -> [N,C,4 segment,4 y,8 x,320 pixels×leads]
    n,c=a.shape[:2]
    return a.reshape(n,c,4,5,4,8,8,8).permute(0,1,2,4,6,3,5,7).reshape(n,c,4,4,8,320)

def spatial(a):
    n,c=a.shape[:2]
    return a.reshape(n,c,-1,4,8,8,8).permute(0,1,2,3,5,4,6).reshape(n,c,-1,4,8,64)

def enc(x,bank,base,adj):
    rms=lambda z:z.square().mean(-1).clamp_min(1e-16).sqrt()
    anchor=tiles(base);t=tiles(bank[:,:,2]);b=tiles(bank[:,:,3]);gap=b-t
    cur=spatial(x);hist=cur-cur.mean(2,keepdim=True)
    scale=hist.square().mean((2,5)).clamp_min(.002**2).sqrt().unsqueeze(2)
    sr=scale.expand(-1,-1,4,-1,-1)
    pfeatures=[]
    def add(f):
        if f.size(2)==1:f=f.expand_as(sr)
        pfeatures.append(f)
    for z in (cur, hist, cur[:,:,1:]-cur[:,:,:-1],cur[:,:,4:]-cur[:,:,:-4],cur[:,:,-4:]-cur[:,:,-5:-1],cur[:,:,-4:]-cur[:,:,-5:-4]):
        mean=z.mean((2,5),keepdim=False).unsqueeze(2);energy=z.square().mean((2,5)).clamp_min(1e-16).sqrt().unsqueeze(2)
        add((mean/scale).asinh());add((energy/scale).asinh())
    add((sr/.02).log());add((cur[:,:,-1].mean(-1).unsqueeze(2)/.1).asinh())
    # Each reference has exactly the same 20-frame information; give physical controls
    # signed and absolute differences and the local projection on the utility contrast.
    for v in (b,t,*[tiles(bank[:,:,i]) for i in (0,1,4,5,6)]):
        err=v-anchor
        add((err.mean(-1)/sr).asinh());add((rms(err)/sr).asinh());add(((err*gap).mean(-1)/sr.square()).asinh())
    add((gap.mean(-1)/sr).asinh());add((rms(gap)/sr).asinh())
    # Cross-component activity is legal and included in every treatment.
    raw=torch.stack(pfeatures,-1);phys=torch.cat((raw,raw.flip(1)),-1)
    sm=spatial(adj.flatten(2,3)).reshape(len(x),2,2,5,4,8,64)
    log=torch.cat((sm.mean(-1),sm.square().mean(-1).clamp_min(1e-18).sqrt()),3)
    log=(log/scale[:,:,None]).asinh().permute(0,1,4,5,2,3).flatten(-2)
    sens=torch.cat((log,log.flip(1)),-1)[:,:,None].expand(-1,-1,4,-1,-1,-1)
    # The centroid candidate gives a label-free estimate of the signed utility.
    known=(2*((anchor-t)*gap).mean(-1)-gap.square().mean(-1))
    return phys,sens,dict(scale=sr,D=gap.mean(-1),D2=gap.square().mean(-1),known=known),gap,anchor

def targets(y,anchor,gap):
    e=tiles(y)-anchor
    return dict(E=e.mean(-1),E2=e.square().mean(-1),DE=(gap*e).mean(-1))

def output(a,c,base,bank):
    rep=lambda z:z.repeat_interleave(5,2).repeat_interleave(8,3).repeat_interleave(8,4)
    return base+rep(a)+rep(c)*(bank[:,:,3]-bank[:,:,2])
