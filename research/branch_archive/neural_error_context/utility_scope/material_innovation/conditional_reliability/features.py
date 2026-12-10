"""Legal low-dimensional descriptors of two already-issued corrections."""

import torch

CHUNKS = (1, 4, 5, 5, 5)
MODES = ("signed", "motion", "displaced", "no_support", "only_history")


def flat(x):
    return x.flatten(1)


def rms(x):
    return flat(x).square().mean(1).sqrt()


def align(a,b,unit):
    a,b=flat(a),flat(b)
    normal=(a.square().mean(1)*b.square().mean(1)).sqrt().clamp_min(unit.square()*1e-5)
    return (a*b).mean(1)/normal


def next_step(x,last):
    return x-torch.cat((last,x[:,:,:-1]),dim=2)


def feature_packs(x,observed_error,b,h,s,history,native):
    """No label or physical source category is available to this interface."""
    assert x.shape==s.shape==history.shape==native.shape
    assert observed_error.shape[2]==12
    last=x[:,:,-1:]
    obs_velocity=x[:,:,1:]-x[:,:,:-1]
    unit=rms(x-x.mean(dim=2,keepdim=True)).clamp_min(3e-6)
    desc=lambda v: (rms(v)/unit).log1p()
    context = [unit.log().clamp(-16,6),desc(obs_velocity),desc(obs_velocity[:,:,-4:]),
               desc(obs_velocity[:,:,-4:]-obs_velocity[:,:,-8:-4]),
               align(last-x[:,:,-5:-4],x[:,:,-5:-4]-x[:,:,-9:-8],unit)]
    motion=obs_velocity[:,:,-12:]
    errors = {"signed":observed_error,"motion":motion,
              "displaced":observed_error.roll((8,16),dims=(-2,-1)),
              "no_support":torch.zeros_like(observed_error),"only_history":observed_error}

    global_shared=(h-last, next_step(h,last), history-s)
    # The strict action-only history arm has no descriptors depending on S, M, or B.
    global_only=(h-last, next_step(h,last), h-h.mean(2,keepdim=True))
    head_fields=(b-h,s-h,native-history,next_step(native,last)-next_step(history,last))
    latent = {}
    splits=[v.split(CHUNKS,dim=2) for v in (*global_shared,*global_only,*head_fields)]
    for k,take in enumerate(zip(*splits)):
        shared, historical, current = take[:3],take[3:6],take[6:]
        step=[unit.new_full(unit.shape,float(k==j)) for j in range(len(CHUNKS))]
        for mode,err in errors.items():
            read = historical if mode=="only_history" else shared
            extra = [desc(z) for z in current] if mode!="only_history" else [torch.zeros_like(unit)]*len(current)
            direction = read[-1] if mode=="only_history" else current[2]
            raw = direction.mean(2)
            support = [align(raw,e.mean(2),unit) for e in err.split(4,dim=2)]
            historic = [align(read[0].mean(2),e.mean(2),unit) for e in err.split(4,dim=2)]
            full = torch.stack([*step,*context,*map(desc,read),*extra,*support,*historic],dim=1)
            latent.setdefault(mode,[]).append(full)
    return {k:torch.stack(f,dim=1) for k,f in latent.items()}
