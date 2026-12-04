"""Observed-history features and an optional pre-issue proposal control."""
import torch

STATE=["u_level","v_level","u_spread","v_spread","u_increment","v_increment","x_gradient","y_gradient"]
MOTION=["early_x","early_y","late_x","late_y","early_speed","late_speed","early_ncc","late_ncc",
        "early_boundary","late_boundary","velocity_disagreement","velocity_dot","direction_cos","confidence_disagreement"]
PROPOSAL=["rms_u","rms_v","rms_first","rms_last","against_departure","along_temporal","along_dx","along_dy"]


def patches(x,y,z):
    view=x.unfold(2,8,1).unfold(3,8,1).permute(0,2,3,1,4,5)
    batch=torch.arange(len(x),device=x.device).view(-1,*([1]*(y.ndim-1)))
    return view[batch,y,z]


def match(reference,previous,positions,radius=4):
    y,x=positions.unbind(-1)
    target=patches(reference,y,x)
    offset=torch.arange(-radius,radius+1,device=x.device)
    oy,ox=torch.meshgrid(offset,offset,indexing="ij")
    offsets=torch.stack((oy.flatten(),ox.flatten()),dim=-1)
    # Stable tie order favors the shortest motion, including exactly flat patches.
    offsets=offsets[torch.argsort(offsets.square().sum(-1),stable=True)]
    locations=positions.unsqueeze(-2)+offsets
    yy,xx=locations.unbind(-1)
    valid=(yy>=0)&(yy<=reference.shape[-2]-8)&(xx>=0)&(xx<=reference.shape[-1]-8)
    source=patches(previous,yy.clamp(0,reference.shape[-2]-8),xx.clamp(0,reference.shape[-1]-8))
    source=(source-source.mean((-2,-1),keepdim=True)).flatten(-3)
    target=(target-target.mean((-2,-1),keepdim=True)).flatten(-3).unsqueeze(-2)
    denom=(source.square().sum(-1)*target.square().sum(-1)).sqrt().clamp_min(1e-15)
    sim=((source*target).sum(-1)/denom).masked_fill(~valid,-2)
    score,choice=sim.max(-1)
    shift=offsets[choice]
    return positions+shift,-shift.double(),score


def summarize(early,late,score_a,score_b):
    norm_a=early.norm(dim=-1)
    norm_b=late.norm(dim=-1)
    diff=(early-late).norm(dim=-1)
    dot=(early*late).sum(-1)
    cos=dot/(norm_a*norm_b).clamp_min(1e-12)
    fields=[early[...,1],early[...,0],late[...,1],late[...,0],norm_a,norm_b,score_a,score_b,
            early.abs().amax(-1).eq(4).double(),late.abs().amax(-1).eq(4).double(),diff,dot,cos,
            diff*score_a*score_b]
    return torch.stack([v.mean((1,2)) for v in fields],dim=-1)


def descriptors(h,scale):
    h=h.double()
    axes=(2,3,4)
    level=h.mean(axes)
    spread=h.std(axes,unbiased=False)
    inc=h.diff(dim=2).square().mean(axes).sqrt()
    gy,gx=torch.gradient(h,dim=(-2,-1))
    state=torch.cat((level,spread,inc,*[g.square().mean((1,2,3,4)).sqrt()[:,None] for g in (gx,gy)]),1)
    h=h/scale.double()
    a,b,c,d=[h[:,:,i:i+2].mean(2) for i in (0,8,10,18)]
    y,x=torch.meshgrid(torch.arange(0,h.shape[-2],8,device=h.device),
                       torch.arange(0,h.shape[-1],8,device=h.device),indexing="ij")
    positions=torch.stack((y,x),dim=-1).expand(len(h),-1,-1,-1)
    middle,late,score_b=match(d,c,positions)
    boundary,_,_=match(c,b,middle)
    _,early,score_a=match(b,a,boundary)
    aligned=summarize(early,late,score_a,score_b)
    shifted=summarize(early.roll(4,2),late,score_a.roll(4,2),score_b)
    return state,aligned,shifted


def proposal(h,b,d):
    h,b,d=h.double(),b.double(),d.double()
    axes=(1,2,3,4)
    rms=d.square().mean((2,3,4)).sqrt()
    gy,gx=torch.gradient(b,dim=(-2,-1))
    dt=b-torch.cat((h[:,:,-1:],b[:,:,:-1]),2)
    def cosine(g):
        return (d*g).mean(axes)/(d.square().mean(axes)*g.square().mean(axes)).sqrt().clamp_min(1e-24)
    scalar=[d[:,:,:10].square().mean(axes).sqrt(),d[:,:,10:].square().mean(axes).sqrt(),
            cosine(h[:,:,-1:]-b),cosine(dt),cosine(gx),cosine(gy)]
    return torch.cat((rms,torch.stack(scalar,dim=1)),1)
