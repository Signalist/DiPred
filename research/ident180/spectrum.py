"""Inspect every physical Gram eigenvalue and same-budget support-age transfer."""
import sys
from .estimator import Estimator,stats,coefficients
from .common import *
from research.transfer180.online import objective

@torch.no_grad()
def run(stage):
    spectra=[];ages=[]
    for seed in SEEDS:
        setup(seed);model=Estimator(seed)
        d=CACHE/'measured'/stage/'B/readout_cum'/str(seed)
        raw=np.memmap(d/'fields.f32','f4','r').reshape(-1,9,2,2,20,32,64)
        trace=pd.read_csv(d/'receipts.csv.gz')
        for i,r in enumerate(rows(stage)):
            obs=observe(r);h=a=obs.h;st=torch.zeros_like(h);mature=[];model.reset();hist=[]
            for k in range(9):
                b=torch.from_numpy(raw[i,k,0].copy()).cuda()[None]
                c=model.delta(h,b,a,st,k);z=b+c
                assert trace.iloc[i*9+k].z==sha(host(z).tobytes())
                p,x=model.pending;y=obs.label(k);g,q,v=stats(x,(y-p)/UNIT)
                eig=torch.linalg.eigvalsh(g.double());reg=torch.linalg.eigvalsh((g+model.prior).double())
                arr=host(eig)[0].reshape(40,6);regs=host(reg)[0].reshape(40,6)
                ids=dict(file=r['file'],domain=r['domain'],start=r['start'],seed=seed,k=k)
                for j,(e,f) in enumerate(zip(arr,regs)):
                    spectra.append(dict(**ids,channel=j//20,lead=j%20+1,**{'eig'+str(ii):v for ii,v in enumerate(e)},
                        condition_capped=e[-1]/max(1e-12,e[0]),rank=int((e>1e-5*e[-1]).sum()),regularized=f[-1]/f[0]))
                offline=float(objective(g,q,v,model.base).mean()*UNIT**2)
                for j,(gg,qq) in enumerate(hist):
                    t=coefficients(gg,qq,model.prior,model.base,model.base,.5,1.)
                    ages.append(dict(**ids,support=j,age=k-j,offline=offline,mse=float(objective(g,q,v,t).mean()*UNIT**2)))
                if k<8:model.update(h,b,a,st,k,y,z)
                hist.append((g,q));res=y-b;mature.extend([b,res]);st=torch.cat([res]+mature,2);h=y
    dest=RESULTS/stage/'B'
    pd.DataFrame(spectra).to_csv(dest/'gram-spectra.csv.gz',index=False)
    pd.DataFrame(ages).to_csv(dest/'support-age.csv.gz',index=False)
if __name__=='__main__':run(sys.argv[1])
