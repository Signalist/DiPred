"""Pure PyTorch issue-time features, also importable from the pinned CL runtime."""
import hashlib
import numpy as np
import torch

def pix(x):
    return x.permute(0,3,4,1,2).reshape(-1,x.shape[1]*x.shape[2])

def queries(native,prev,h,s):
    post=native(torch.cat([h[:,:,-10:],s[:,:,:10]],2).contiguous())[:,:,:10]-s[:,:,10:]
    if prev is None:
        earlier=measured=torch.zeros_like(post)
    else:
        prior=native(torch.cat([prev[:,:,-10:],h[:,:,:10]],2).contiguous())
        earlier=prior[:,:,10:]-s[:,:,:10]
        measured=h[:,:,10:]-prior[:,:,:10]
    return measured,earlier,post

def inputs(fields,arm,rows,j):
    measured,early,late=fields
    if arm=='late_only':early=torch.zeros_like(early)
    if arm in ('late_only','unmeasured'):measured=torch.zeros_like(measured)
    if arm=='scrambled':
        perms=[]
        for row in rows:
            key=str((row['file'],row['start'],j,372)).encode()
            seed=int.from_bytes(hashlib.sha256(key).digest()[:4],'little')
            perms.append(np.random.RandomState(seed).permutation(10))
        order=torch.as_tensor(np.stack(perms),device=measured.device)
        measured=measured.gather(2,order[:,None,:,None,None].expand_as(measured))
    return torch.cat([pix(v) for v in (measured,early,late)],1)


def native(n,h,grad):
    if not grad:return n(h.contiguous())
    net=n.predictor
    return type(net).rollout.__wrapped__(net,(h.contiguous()-n.mean)/n.std,seed=500000,sign=0)*n.std+n.mean

def decode(x,w):
    return (pix(x)@w).reshape(len(x),32,64,2,5).permute(0,3,4,1,2)

def issue(n,h,s,w,regime,train=False):
    # s is the strong CL issue on the current measured history. All state changes
    # below use synthetic provisional frames. The stream commits only the final cat.
    parts=[s[:,:,:5]]
    internal=torch.cat([h[:,:,5:],parts[0]],2)
    for k in range(1,4):
        ref=s[:,:,5*k:5*(k+1)]
        delta=native(n,internal,train and regime=='full' and internal.requires_grad)[:,:,:5]-ref
        p=ref+decode(delta,w[k-1])
        parts.append(p)
        action=ref if regime=='fixed' else p
        internal=torch.cat([internal[:,:,5:],action],2)
        if regime=='stop':internal=internal.detach()
    return torch.cat(parts,2)

