"""Factor the proper state score into detection and the sign of significant errors."""
import torch
import pandas as pd
from fit_state import device
from common import ROOT,ROLES,load,states,threshold
from benchmark_states import codes
from train_error import restored
from score_error import push

@torch.inference_mode()
def main():
    device()
    tau=threshold()
    stats=torch.load(ROOT/'train_priors.pt',map_location='cuda')
    binned=torch.load(ROOT/'conditional_priors.pt',map_location='cuda')['both']
    nets={arm:restored(arm,42) for arm in ('mt','mix_ce','mix_cond','state_only')}
    rows=[]
    for role in ROLES[1:]:
        d=load(role)
        for i in range(0,len(d['rows']),8):
            ix=slice(i,i+8)
            z,e=[d[k][ix].cuda() for k in ('z','e')]
            cls=states(e,tau)
            outer=cls!=1
            pri=stats['prior'][None,:,:,:,None,None].expand(len(z),-1,-1,-1,32,64)
            avg=stats['mean'][None,:,:,:,None,None].expand_as(pri)
            methods={'prior':(pri,avg),'both':(binned[codes(z,tau,'both')].movedim(-1,3),avg)}
            for name,net in nets.items():
                _,logits,amps=net(z,tau)
                methods[name]=(logits.softmax(3),amps if name in ('mix_ce','mix_cond') else avg)
            for name,(p,am) in methods.items():
                active=(p[:,:,:,0]+p[:,:,:,2]).clamp(1e-8,1-1e-7)
                signprob=(p[:,:,:,2]/active).clamp(1e-7,1-1e-7)
                sign_loss=-torch.where(cls==2,signprob,1-signprob).log()*outer
                det_loss=-torch.where(outer,active,1-active).log()
                amp_error=(am.gather(3,cls.unsqueeze(3)).squeeze(3)-e).square()
                def field(a):return a.mean((1,3,4))
                push(rows,dict(outer=field(outer.float()),detection_nll=field(det_loss),
                    sign_nll_contribution=field(sign_loss),conditional_mse_outer_contribution=field(amp_error*outer),
                    conditional_mse_neutral_contribution=field(amp_error*~outer)),d['rows'][ix],dict(split=role,arm=name),True)
    raw=pd.DataFrame(rows)
    raw.to_csv(ROOT/'direction_frames.csv.gz',index=False)
    cols=['outer','detection_nll','sign_nll_contribution','conditional_mse_outer_contribution','conditional_mse_neutral_contribution']
    m=raw.groupby(['split','arm','file'])[cols].mean().groupby(['split','arm']).mean()
    m['nll_if_outer']=m.sign_nll_contribution/m.outer
    m['mse_if_outer']=m.conditional_mse_outer_contribution/m.outer
    m.to_csv(ROOT/'direction_means.csv')
if __name__=='__main__':
    main()
