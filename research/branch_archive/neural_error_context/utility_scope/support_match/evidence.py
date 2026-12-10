"""Extract legal local descriptors of genuinely held observed suffixes."""
import hashlib
import json
import os
from pathlib import Path
import sys
import torch
from torch.nn import functional as F

HERE=Path(__file__).resolve().parent
SCOPE=HERE.parent
REVERSE=SCOPE/'reverse_observer'
HIST=SCOPE/'history_state'
sys.path.insert(0,str(REVERSE))
from issued import bundle as issued_bundle, source_id
from spatial_cycle import center_net, hist_fields
from state_data import file_hash
from fit_state import device
from shadow_operator.shadow_data import HistoryReference
sys.path.insert(0,str(HIST))
from transition import HistoryTransition

CACHE=Path(os.getenv('DIPRED_SUPPORT_MATCH_CACHE','/tmp/dipred-support-match-v1'))
CUTS=(8,12,16)
KEYS=12
VALUE=12
TRAIN=('fit','sim_fit','train')
VALID=('source_selection','sim_validation','valid')
DEVELOPMENT=('well_confirmation','well_replication','seoul','convection')

def normalize(x):
    mean=x.mean(2,True)
    var=(x-mean).square().mean(2)
    scale=(F.avg_pool2d(var,7,1,3,count_include_pad=False)+.02*var.mean((-2,-1),True)+1e-12).sqrt().unsqueeze(2)
    return mean,scale

def pool(x):
    # Work on a 4-by-4 physical block, preserving candidate and lead identities.
    return F.avg_pool2d(x.reshape(-1,1,32,64),4).reshape(*x.shape[:-2],8,16)

def key(x,forecast,delta):
    # forecast B,2,J,L,32,64; use only x to form each forecast origin's scale.
    m,s=normalize(x)
    last=x[:,:,-1:]
    last_rel=((last-m)/s)[:,:,None]
    trend=((last-x[:,:,-5:-4])/s)[:,:,None]
    p=(forecast-last[:,:,None])/s[:,:,None]
    d=delta/s[:,:,None]
    last_rel=last_rel.expand_as(d)
    trend=trend.expand_as(d)
    desc=pool(torch.cat((last_rel.asinh(),trend.asinh(),p.asinh(),d.asinh(),d.abs().log1p()),dim=1))
    t=torch.arange(1,d.shape[3]+1,device=x.device,dtype=x.dtype)
    times=torch.stack((t/20,torch.log1p(t)/3.1))[None,:,None,:,None,None].expand(len(x),-1,d.shape[2],-1,8,16)
    return torch.cat((desc,times),1).permute(0,2,3,1,4,5),s

class Support:
    def __init__(self):
        self.ff=HistoryReference()
        ck=torch.load(HIST/'history.pt',map_location='cpu')
        self.transition=HistoryTransition().cuda()
        self.transition.load_state_dict(ck['weights'])
        self.transition.eval().requires_grad_(False)

    @torch.no_grad()
    def forecasts(self,prefix):
        last=prefix[:,:,-1:]
        t=torch.arange(1,5,device=prefix.device,dtype=prefix.dtype)[None,None,:,None,None]
        avg_change=(last-prefix[:,:,-5:-4])/4
        lin=last+t*avg_change
        return self.ff(prefix)[:,:,:4],torch.stack((self.transition(prefix,4),lin),2)

    @torch.no_grad()
    def __call__(self,x):
        keys=[];signed=[];absolute=[]
        for c in CUTS:
            prefix=x[:,:,:c].contiguous()
            h,aux=self.forecasts(prefix)
            p=h[:,:,None].expand_as(aux)
            d=aux-p
            labels=x[:,:,c:c+4]
            k,s=key(prefix,p,d)
            res=(labels[:,:,None]-p)/s[:,:,None]
            v1=value(res,d/s[:,:,None])
            v2=value(res.abs(),d/s[:,:,None])
            keys.append(k.flatten(1,2))
            signed.append(v1.flatten(1,2))
            absolute.append(v2.flatten(1,2))
        return tuple(torch.cat(v,1) for v in (keys,signed,absolute))

def value(err,d):
    e=err.asinh()
    m=d.asinh()
    sign_features=(e,e.abs(),e.square().clamp(max=20),e*m,e.flip(1)*m,e*m.flip(1))
    a=torch.cat(sign_features,1)
    return pool(a).permute(0,2,3,1,4,5)

def identity(role):
    root=SCOPE.parent
    files=[Path(__file__),HIST/'history.pt',HIST/'transition.py',SCOPE/'shadow_operator/shadow_data.py',
           root/'combination/multi/combine_fforma6.json',REVERSE/'expanded_hist_affine_42_1200.pt']
    return dict(role=role,upstream=source_id(role),files={p.name:file_hash(p) for p in files})

@torch.no_grad()
def support_cache(role,pack):
    CACHE.mkdir(exist_ok=True,parents=True)
    info=identity(role)
    tag=hashlib.sha256(json.dumps(info,sort_keys=True).encode()).hexdigest()[:18]
    p=CACHE/f'{role}_{tag}.pt'
    if p.exists():
        data=torch.load(p,map_location='cpu')
        if data['identity']!=info:
            raise RuntimeError(f'Cache identity drift: {role}')
        return data
    eng=Support()
    h=center_net('history')
    x,z,_=pack['data']
    tensors=[]
    for i in range(0,len(x),10):
        a=x[i:i+10].cuda()
        b=z[i:i+10].cuda()
        tensors.append([v.cpu() for v in (*eng(a),h(a,b))])
    values=[torch.cat(v) for v in zip(*tensors)]
    data=dict(identity=info,tensors=values)
    staged=p.with_suffix('.'+str(os.getpid())+'.part')
    torch.save(data,staged)
    staged.replace(p)
    (HERE/f'{role}_support.json').write_text(json.dumps(dict(info,cache=file_hash(p),windows=len(x)),indent=2)+'\n')
    print('support',role,len(x),flush=True)
    return data

def pack(role):
    fields=issued_bundle(role)
    support=support_cache(role,fields)
    return (*fields['data'],*support['tensors']), fields['rows']

if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser()
    p.add_argument('roles',nargs='+',choices=TRAIN+VALID+DEVELOPMENT)
    a=p.parse_args()
    device()
    for role in a.roles:
        pack(role)
