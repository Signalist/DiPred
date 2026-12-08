"""Offline attribution. Future fields used here never enter the stream or a trained readout."""
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as nnf
from .data import Bases, OUT, ROLES, read_cases, common_tape, common_windows
from .model import evolve, shifted
from .fit import load_weights

AXES = (1,2,3,4)


def fields(b,p,y):
    return {'B':b,'R':y-b,'C':p-b,'X':y,'P':p}


def pooled(s):
    n,c,t,h,w = s.shape
    return nnf.avg_pool2d(s.transpose(1,2).reshape(n*t,c,h,w),8).reshape(n,t,-1).double()


def fit_latents(uv,tape,proto):
    series = {k:[] for k in ('B','R','C','X','P')}
    for i,j,h,r,b,p,y in common_windows(uv,tape,proto):
        for k,v in fields(b,p,y).items():
            series[k].append(pooled(v))
    models = {}
    for k,seq in series.items():
        s = torch.cat(seq)
        mu = s.mean((0,1))
        centered = s-mu
        flat = centered.flatten(0,1)
        _,vec = torch.linalg.eigh(flat.mT @ flat)
        U = vec[:,-12:]
        z = centered @ U
        a,v = z[:,:-1].flatten(0,1), z[:,1:].flatten(0,1)
        gram = a.mT @ a
        M = torch.linalg.solve(gram+.001*gram.diag().clamp_min(1e-12).diag(),a.mT@v)
        models[k] = (mu,U,M)
    return models


def record(rows,i,j,results,role,protocol,**values):
    arrays = {k:v.detach().cpu().numpy() for k,v in values.items()}
    for n in range(len(next(iter(arrays.values())))):
        row = rows[i+n]
        results.append(dict(role=role,protocol=protocol,file=row['file'],start=row['start'],
                            re=row['re'],block=j+1,**{k:float(v[n]) for k,v in arrays.items()}))


def spatial_band(v):
    # Unitary two-sided spectrum; masks partition every Fourier cell exactly once.
    ft = torch.fft.fft2(v, norm='ortho')
    fy = torch.fft.fftfreq(v.shape[-2],device=v.device)[:,None]
    fx = torch.fft.fftfreq(v.shape[-1],device=v.device)
    return ft, (fy.square()+fx.square())>=.25**2


def moment(v):
    return v.abs().square().mean(AXES)


def complement(b,r):
    fb,mask = spatial_band(b)
    fr,_ = spatial_band(r)
    output={}
    pairs = [('time',b.diff(dim=2),r.diff(dim=2)),('dx',b.diff(dim=-1),r.diff(dim=-1)),
             ('dy',b.diff(dim=-2),r.diff(dim=-2)),('low_k',fb*~mask,fr*~mask),('high_k',fb*mask,fr*mask)]
    ft_b,ft_r=(torch.fft.fft(v,dim=2,norm='ortho') for v in (b,r))
    freq=torch.fft.fftfreq(b.shape[2],device=b.device).abs().view(1,1,-1,1,1)
    for name,band in [('low_t',(freq>0)&(freq<.19)),('high_t',freq>=.19)]:
        pairs.append((name,ft_b*band,ft_r*band))
    for name,u,v in pairs:
        eb,er,ex = moment(u),moment(v),moment(u+v)
        cross = 2*(u.conj()*v).real.mean(AXES)
        output.update({name+'_B':eb,name+'_R':er,name+'_X':ex,name+'_2BR':cross,
                       name+'_closure':(ex-eb-er-cross).abs()})
        if name.endswith(('_k','_t')):
            cross_power = u.conj()*v
            output[name+'_phase_cos'] = cross_power.real.sum(AXES)/cross_power.abs().sum(AXES).clamp_min(1e-25)
            # Projection of residual onto the local native Fourier phase (per coefficient).
            aligned = cross_power.real.square()/u.abs().square().clamp_min(1e-25)
            output[name+'_in_phase_R'] = aligned.mean(AXES)
    return output


def lag_corr(a,b):
    return (a*b).mean(AXES)/(moment(a)*moment(b)).sqrt().clamp_min(1e-24)


def assess_latent(s,model):
    mu,U,M = model
    v = pooled(s)-mu
    z = v@U
    out={'pca_retained':z.square().sum(-1).mean(1)/v.square().sum(-1).mean(1).clamp_min(1e-20),
         'spectral_radius':torch.linalg.eigvals(M).abs().max().expand(len(s))}
    for d in (1,5,10):
        y,z0 = z[:,d:],z[:,:-d]
        out['latent_mse_'+str(d)]=(z0@torch.linalg.matrix_power(M,d)-y).square().mean((1,2))
        out['persist_mse_'+str(d)]=(z0-y).square().mean((1,2))
    ft = torch.fft.fft(s,dim=2,norm='ortho')
    hi = torch.fft.fftfreq(s.shape[2],device=s.device).abs().view(1,1,-1,1,1)>=.19
    out['high_t']=moment(ft*hi)
    dyn = s-s.mean(2,keepdim=True)
    fourier,mask = spatial_band(dyn)
    out.update(time_lag1=lag_corr(dyn[:,:,1:],dyn[:,:,:-1]),space_lagx=lag_corr(dyn[...,1:],dyn[...,:-1]),
               space_lagy=lag_corr(dyn[...,1:,:],dyn[...,:-1,:]),dynamic_power=moment(dyn),
               mean_power=moment(s.mean(2,keepdim=True)), high_k_dynamic=moment(fourier*mask))
    return out


def gradient(h,r,b,p,y,ops):
    target = 2*(p-y)/p[0].numel()
    results = []
    for name,offset,boundary in [('physical',0,h),('residual',b,r)]:
        f = p.detach().clone().requires_grad_(True)
        state = f-offset
        err = state-evolve(shifted(state,boundary),ops[name])
        g, = torch.autograd.grad(err.square().mean(AXES).sum(),f)
        g = g.detach()
        dot = (g*target).sum(AXES)
        rms = moment(g).sqrt()
        normalized = g/rms[:,None,None,None,None].clamp_min(1e-20)
        out = dict(dot=dot,cosine=dot/(g.flatten(1).norm(dim=1)*target.flatten(1).norm(dim=1)).clamp_min(1e-24),
                   grad_rms=rms,optimal_signed_rms=((p-y)*normalized).mean(AXES))
        for step in (.00001,.0001,.001,.005):
            out['mse_change_'+str(step)]=moment((p-step*normalized-y).double())-moment((p-y).double())
        results.append((name,out))
    return results


def main():
    base=Bases()
    train,rows=read_cases('fit')
    for proto in ('A','B'):
        latent=fit_latents(train,common_tape(base,'fit',proto,train,rows),proto)
        arrays={k+'_'+part:value.cpu().numpy() for k,v in latent.items() for part,value in zip(('mu','U','M'),v)}
        np.savez_compressed(OUT/f'latent-{proto}.npz',**arrays)
        ops,_=load_weights(proto)
        for role in ROLES:
            uv,meta=read_cases(role)
            pair=common_tape(base,role,proto,uv,meta)
            algebra,states,grad=[],[],[]
            for i,j,h,r,b,p,y in common_windows(uv,pair,proto):
                record(meta,i,j,algebra,role,proto,**complement(b.double(),(y-b).double()))
                for name,field in fields(b,p,y).items():
                    new=[]
                    metrics=assess_latent(field,latent[name])
                    if j:
                        prev_b,prev_p=pair[i:i+len(y),j-1].cuda().unbind(1)
                        prev_y=uv[i:i+len(y),:,20*j:20*j+20].cuda()
                        prev=fields(prev_b,prev_p,prev_y)[name]
                        mu,U,M=latent[name]
                        z0=(pooled(prev[:,:,-1:])-mu)@U
                        z1=(pooled(field[:,:,:1])-mu)@U
                        metrics.update(boundary_mse=(z0@M-z1).square().mean((1,2)),
                                       boundary_persist=(z0-z1).square().mean((1,2)))
                    record(meta,i,j,new,role,proto,**metrics)
                    states.extend(dict(field=name,**row) for row in new)
                if role=='selection':
                    for name,values in gradient(h,r,b,p,y,ops):
                        new=[]
                        record(meta,i,j,new,role,proto,**values)
                        grad.extend(dict(constraint=name,**row) for row in new)
            for name,table in [('complement',algebra),('states',states),('gradients',grad)]:
                if table:
                    pd.DataFrame(table).to_csv(OUT/f'{role}-{proto}-{name}.csv.gz',index=False)
            print(proto,role,flush=True)

if __name__=='__main__':
    main()

