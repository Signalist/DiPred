"""Small features of 20 genuinely observed velocity fields."""
import hashlib
import torch
from torch.nn import functional as F

CURRENT = ['persist_var','persist_v1','persist_v4','persist_last','persist_lag1','persist_lag4','persist_recent']
TIME = ['rho_area','rho_cross','struct_late_ratio','rho_short_delta','rho_local_spread',
        'freq_peak','freq_low','freq_mid','freq_high','freq_entropy']
PAIR_FEATURES = ['energy_obs_ratio','angle_history_boundary','angle_recent_trend','early_energy','late_energy']

def power(x):
    return x.square().flatten(1).mean(1)

def angle(a,b):
    return (a*b).flatten(1).mean(1)/(power(a)*power(b)).clamp_min(1e-30).sqrt()

def logratio(a,b,minimum=1e-12):
    return (a/b.clamp_min(minimum)).clamp_min(minimum).log()

def persistence(x):
    var=power(x-x.mean(2,keepdim=True)).clamp_min(1e-11)
    dx=x[:,:,1:]-x[:,:,:-1]
    lag4=x[:,:,4:]-x[:,:,:-4]
    center=x.mean(2,keepdim=True)
    return var, torch.stack((var.log(),logratio(power(dx),var),logratio(power(lag4),var),
        logratio(power(x[:,:,-1:]-center),var),angle(dx[:,:,1:],dx[:,:,:-1]),
        angle(lag4[:,:,4:],lag4[:,:,:-4]),logratio(power(dx[:,:,-4:]),power(dx))),1)

def directional(x,delta,history,var):
    e=power(delta)
    return torch.stack((logratio(e,var),angle(delta,history-x[:,:,-1:]),
        angle(delta,(x[:,:,-4:]-x[:,:,-8:-4]).mean(2,True).expand_as(delta)),
        logratio(power(delta[:,:,:5]),e),logratio(power(delta[:,:,-5:]),e)),1)

def local_mean(x):
    n=x.shape[0]
    # 8-by-8 cell blocks. Preserve components and time in the local statistic.
    return x.reshape(n,2,x.shape[2],4,8,8,8).mean((1,2,4,6)).flatten(1)

def corr(x,local=False):
    c=x-x.mean(2,keepdim=True)
    max_lag=min(8,x.shape[2]-2)
    avg=local_mean if local else power
    out=[]
    for k in range(1,max_lag+1):
        a,b=c[:,:,k:],c[:,:,:-k]
        if local:
            den=local_mean(a.square()+b.square())
            err=local_mean((a-b).square())
        else:
            den=power(a)+power(b)
            err=power(a-b)
        val=(1-err/den.clamp_min(1e-12)).clamp(-1,1)
        out.append(torch.where(den<=1e-12,torch.zeros_like(val),val))
    return torch.stack(out,1)

def positive_area(c):
    positive=(c>0).cumprod(1)
    return .5+(c.clamp_min(0)*positive).sum(1)

def turnover(x):
    c=corr(x)
    k=torch.arange(1,9,device=x.device)[None,:].expand_as(c)
    cross=torch.where(c<=0,k,torch.full_like(k,9)).amin(1).float()
    t=positive_area(c)
    small=(positive_area(corr(x[:,:,:10]))-positive_area(corr(x[:,:,-10:])))
    local=positive_area(corr(x,True)).std(1,unbiased=False)
    v=x-x.mean(2,True)
    w=torch.hann_window(20,periodic=False,device=x.device,dtype=x.dtype)[None,None,:,None,None]
    bins=torch.fft.rfft(v*w,dim=2).abs().square().mean((1,3,4))[:,1:]
    total=bins.sum(1,keepdim=True)
    freq=bins/total.clamp_min(1e-12)
    peak=(freq*torch.arange(1,11,device=x.device)[None,:]).sum(1)
    entropy=-(freq*freq.clamp_min(1e-12).log()).sum(1)
    return torch.stack((t,cross,logratio(1-c[:,7],1-c[:,0],1e-6),small,local,peak,
                        freq[:,:2].sum(1),freq[:,2:5].sum(1),freq[:,5:].sum(1),entropy),1)

def shuffled_order(x):
    rows=[]
    for frame in x:
        seed=int.from_bytes(hashlib.sha256(frame.detach().cpu().contiguous().numpy().tobytes()).digest()[:8],'little')
        order=torch.randperm(20,generator=torch.Generator().manual_seed(seed)).to(x.device)
        rows.append(frame[:,order])
    return torch.stack(rows)

