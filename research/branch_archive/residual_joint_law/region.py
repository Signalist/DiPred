import pandas as pd
import torch
from common import load
from fit_state import device,probability
from law import ROOT,Law,patch,gaussian,pin

def features(z,s):
    n=len(z)
    history=z[:,2:42].reshape(n,2,20,32,64)
    ref=z[:,42:82].reshape_as(history)
    amp,coh=[],[]
    for a in [history,ref]:
        sub=a[:,0,:,12:20,28:36]
        sub=sub-sub.mean(1,keepdim=True)
        local=sub.square().mean((1,2,3)).clamp_min(1e-9).sqrt()
        spatial_mean=sub.mean((-1,-2)).square().mean(1).clamp_min(1e-9).sqrt()
        amp.append(local.log())
        coh.append((spatial_mean/local).log())
    return patch(s).square().mean((1,2,3)).sqrt(),torch.stack(amp,1),torch.stack(coh,1)

def issue(x,offset,ck):
    h=((x-ck['mean'])/ck['sd']).clamp(-3,3)
    return offset*(ck['beta'][0]+h@ck['beta'][1:]).exp()

def main():
    device()
    rows=[]
    weights={}
    for fold in ['all','omit0','omit1','omit2']:
        law=Law('independent',fold)
        for role in ['fit','source_selection','development','historical']:
            data=load(role)
            with torch.no_grad():
                ids=[i for i,r in enumerate(data['rows']) if role!='fit' or r['file'] in law.params['files']]
                z=data['z'][ids].cuda()
                s=torch.cat([law.scale(b) for b in z.split(12)])
                off,a,c=features(z,s)
                target=patch(data['e'][ids].cuda()).mean((1,2,3))
                meta=[data['rows'][i] for i in ids]
            for arm,x in [('amplitude',a),('coherence',c)]:
                if role=='fit':
                    p=torch.tensor(probability(meta),device='cuda').double()
                    x=x.double()
                    m=p@x
                    sd=(p@(x-m).square()).sqrt().clamp_min(1e-5)
                    h=((x-m)/sd).clamp(-3,3)
                    h=torch.cat([torch.ones_like(h[:,:1]),h],1)
                    beta=torch.zeros(3,device='cuda',dtype=torch.float64,requires_grad=True)
                    opt=torch.optim.LBFGS([beta],lr=1,max_iter=100,line_search_fn='strong_wolfe',tolerance_grad=1e-10)
                    def closure():
                        opt.zero_grad()
                        log=h@beta
                        loss=p@(log+.5*(target/off).double().square()*(-2*log).exp())+.05*beta[1:].square().sum()
                        loss.backward()
                        return loss
                    opt.step(closure)
                    weights[fold,arm]=dict(mean=m.float(),sd=sd.float(),beta=beta.detach().float())
                else:
                    sd=issue(x,off,weights[fold,arm])
                    v=torch.stack([gaussian(target,sd),pin(target,1.6448536*sd),(target.abs()<=1.6448536*sd).float(),3.2897072*sd],1).cpu().numpy()
                    rows.extend(dict(split=role,refit=fold,arm=arm,**r,reg_crps=u,reg_pin95=q,reg_cov90=cov,reg_width90=w) for r,(u,q,cov,w) in zip(meta,v))
    torch.save(weights,ROOT/'region.pt')
    pd.DataFrame(rows).to_csv(ROOT/'region_windows.csv.gz',index=False)
if __name__=='__main__':main()
