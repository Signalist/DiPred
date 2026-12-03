"""Legal same-window readout designs; no target argument."""
import torch
from state_data import pack

def delay(v,n):
    return torch.cat((torch.zeros_like(v[:,:n]),v[:,:-n]),1)

def prefix_state(net,raw,visible):
    """Restrict explicit predicted-frame features BEFORE encoding/time mixing.
    Channels 0:32 and 64:96 contain measured history and measured differences.
    """
    masked=raw.clone()
    masked[:,visible:,...,32:64]=0
    masked[:,visible:,...,96:]=0
    return net(masked)[1][:,visible-1]

def sketch(v):
    if v.shape[-1]==16:
        return v
    # Data-independent seeded isometry, common to representations of equal width.
    g=torch.Generator().manual_seed(731+v.shape[-1])
    q=torch.linalg.qr(torch.randn(v.shape[-1],16,generator=g))[0].to(v)
    return v@q

def designs(a,v,raw,outputs,full=False):
    lead=torch.linspace(0,1,20,device=a.device)[None,:,None,None,None].expand_as(a[...,:1])
    shared=torch.cat((torch.ones_like(lead),lead,lead.square(),raw.square().mean(-1,keepdim=True).sqrt(),
                      pack(v),a),-1)
    aux={'A':torch.zeros_like(a),'history_feature':delay(a,1)}
    for arm,(delta,z,f) in outputs.items():
        aux[arm+'_prev']=delay(z,1)
        aux[arm+'_same']=z
        if arm=='k1':
            aux.update(k1_same=z,k1_delta=delay(delta,1),encoder_prev=delay(f,1))
        if arm in ('k4','fir'):
            aux[arm+'_last4']=torch.cat([delay(z,l) for l in range(1,5)],-1)
    start=0 if full else 1
    result={k:torch.cat((shared,sketch(u)),-1)[:,start:] for k,u in aux.items()}
    for arm in ('fir','k4'):
        if arm in outputs:
            result[arm+'_full4']=torch.cat((shared,aux[arm+'_last4']),-1)[:,start:]
    return result
