"""Read issued fields and actual states. Counterfactuals and optimal lags are diagnostics."""
import sys
from .design import *

CF=('map','meanCF','gainCF','zeroCF','full')


def cosine(x,y):
    den=x.square().mean((-2,-1))*y.square().mean((-2,-1))
    return torch.where(den>1e-30,(x*y).mean((-2,-1))/den.sqrt(),torch.nan)


def lag(x,y):
    # Fixed full-window normalization, zero padded lagged covariance. Phase oracle for diagnostics.
    n=512;xx=torch.fft.rfft(x,n=n,dim=1);yy=torch.fft.rfft(y,n=n,dim=1)
    c=torch.fft.irfft((xx.conj()*yy).mean(-1),n=n,dim=1)/200
    ix=torch.arange(-10,11,device=x.device);den=(x.square().mean((1,2))*y.square().mean((1,2))).sqrt()
    cor=c[:,ix]/den[:,None].clamp_min(1e-30);best=cor.argmax(1)
    return ix[best],cor.gather(1,best[:,None])[:,0]


@torch.no_grad()
def run(role):
    result=[];ident=[];lf=[];keys=[]
    for seed in SEEDS:
        nets=models(seed)
        for name in files(role,seed):
            meta,raw=fields(role,name,seed);prior={a:torch.zeros(2,8,device=w.DEVICE,dtype=torch.float64) for a in ('linear','cosa')}
            prior_a={}
            for k,group in meta.groupby('k'):
                m=group.set_index('arm');p=snap(role,name,k);args=issue_args(p)
                issued=lambda a:gpu(raw[int(m.loc[a].offset)])[None]
                r=issued('map');design=Design(args,r,nets,False);ref=design.ref;last=args[0][0,:,-1].double().flatten(1)
                y=flat(gpu(np.load(p.with_name(str(k)+'-label.npy')))).double();ym=y.mean(1,keepdim=True);yv=y-ym
                rm=ref.mean(1,keepdim=True);rv=ref-rm;dr=ref.diff(dim=1);dy=y.diff(dim=1)
                l0,c0=lag(rv,yv)
                for a in ('linear','cosa'):
                    z=issued(a);out=flat(z).double();assert w.gpu_hash(z[0])==m.loc[a].issued
                    eff=prior[a]*(design.gate if a=='cosa' else 1.)
                    ac=1+eff[:,7];d=SCALE*(design.C*eff[:,:7,None]).sum(1)
                    want=ref*ac[:,None,None]+d[:,None];om=out.mean(1,keepdim=True);ov=out-om
                    err=[(out-want).abs().amax((1,2)),(ov-ac[:,None,None]*rv).abs().amax((1,2)),
                         (out.diff(dim=1)-ac[:,None,None]*dr).abs().amax((1,2)),
                         ((out[:,0]-last)-(ac[:,None]*(ref[:,0]-last)+d+(ac-1)[:,None]*last)).abs().amax(1)]
                    assert max(float(v.max()) for v in err)<3e-6
                    l1,c1=lag(ov,yv);oracle=(rv*yv).mean((1,2))/rv.square().mean((1,2)).clamp_min(1e-30)
                    counter=[ref,om+rv,rm+ov,om.expand_as(out),out]
                    common=dict(role=role,cohort=m.iloc[0].cohort,seed=seed,file=name,k=k,arm=a)
                    clead=torch.stack([(v-y).square().mean(-1) for v in counter])
                    lf.append(clead.cpu().numpy());keys.append(common)
                    for ch in (0,1):
                        ident.append(dict(**common,ch=ch,a=float(ac[ch]),previous_a=prior_a.get((a,ch),np.nan),oracle_gain=float(oracle[ch]),
                              max_field=float(err[0][ch]),max_centered=float(err[1][ch]),max_internal=float(err[2][ch]),max_boundary=float(err[3][ch]),
                              condition_closure=design.closure,lag_map=int(l0[ch]),lag_issued=int(l1[ch]),corr_map_at_best=float(c0[ch]),corr_issued_at_best=float(c1[ch]),
                              static_coeff=' '.join(format(v,'.17g') for v in eff[ch,:7].tolist()),state=' '.join(format(v,'.17g') for v in prior[a][ch].tolist())))
                        prior_a[a,ch]=float(ac[ch])
                    for tag,v in zip(CF,counter):
                        step=v.diff(dim=1,prepend=last[:,None]);ystep=y.diff(dim=1,prepend=last[:,None])
                        for band,(lo,hi) in BANDS.items():
                            vp=v[:,lo:hi];yp=y[:,lo:hi];vm=vp.mean(1,keepdim=True);tm=yp.mean(1,keepdim=True)
                            vv=vp-vm;tv=yp-tm;ve=vv.square().mean((1,2));te=tv.square().mean((1,2))
                            values=torch.stack([(vp-yp).square().mean((1,2)),(vm-tm).square().mean((1,2)),(vv-tv).square().mean((1,2)),
                                 (step[:,lo:hi]-ystep[:,lo:hi]).square().mean((1,2)),ve,te,cosine(vv,tv),
                                 (step[:,max(lo,1):hi]-ystep[:,max(lo,1):hi]).square().mean((1,2)),
                                 (step[:,0]-ystep[:,0]).square().mean(1),ve/te.clamp_min(1e-30)],1).cpu().numpy()
                            for ch,line in enumerate(values):
                                result.append(dict(**common,ch=ch,band=band,case=tag,**dict(zip(('mse','mean_mse','var_mse','step_mse','pred_energy','truth_energy','direction','internal_step_mse','boundary_mse','energy_ratio'),line))))
                    prior[a]=torch.tensor(np.fromstring(m.loc[a].z_after,sep=' '),device=w.DEVICE).reshape(2,8)
    out=OUT/'attribution';out.mkdir(exist_ok=True)
    pd.DataFrame(result).to_csv(out/(role+'-bands.csv.gz'),index=False)
    pd.DataFrame(ident).to_csv(out/(role+'-identity.csv.gz'),index=False)
    pd.DataFrame(keys).to_csv(out/(role+'-lead.csv.gz'),index=False)
    np.savez_compressed(out/(role+'-lead.npz'),values=np.stack(lf),cases=CF)
    print('checked affine fields',role,len(ident)//2,flush=True)


if __name__=='__main__':
    w.setup()
    for r in sys.argv[1:]:run(r)
