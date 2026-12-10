"""Train-only shared-time signed readout of modal error, including privileged bounds."""
import pandas as pd
import torch
from fit_state import probability,device
from state_data import UNIT
from modes import ROOT,coefficients
from prepare import CACHE,ROLES

MODES=('full','mean_history','current','external','norms')

def design(series,mode):
    h,b,i,j=series.unbind(2)[:4]
    if mode=='external':
        i,j=series.unbind(2)[4:]
    if mode=='mean_history':
        h=h.mean(-1,keepdim=True).expand_as(h)
    def repeat(z):
        return z.expand_as(b)
    def delta(v):
        return torch.cat((torch.zeros_like(v[:,:,:1]),v.diff(dim=-1)),-1)
    t=torch.linspace(-1,1,20,device=b.device).expand_as(b)
    hs=h.square().mean(-1,keepdim=True).sqrt()
    bs=b.square().mean(-1,keepdim=True).sqrt()
    control=[torch.ones_like(t),t,t.square(),repeat(hs),repeat(bs)]
    signed=[repeat(h[:,:,-1:]),repeat(h[:,:,-4:].mean(-1,keepdim=True)),repeat(h[:,:,-8:-4].mean(-1,keepdim=True)),h,
            b,delta(b),repeat(b.mean(-1,keepdim=True)),repeat(b[:,:,:1]),i,delta(i),j,delta(j)]
    if mode=='current':
        signed[5:8]=[torch.zeros_like(b),b,b]
    if mode=='norms':
        signed=[torch.zeros_like(b) for v in signed]
    return torch.stack(control+signed+[t*v for v in signed],-1)

def target(data,base):
    return coefficients((data['truth']-data[base]).cuda()/UNIT,data['history_basis'].cuda())

@torch.inference_mode()
def main():
    device()
    train=torch.load(CACHE/'fit.pt')
    p=torch.tensor(probability(train['rows']),device='cuda',dtype=torch.float64)
    models={}
    for mode in MODES:
        design_matrix=design(train['history_features'].cuda(),mode).double()
        w=p[:,None,None,None]/80
        rms=(w*design_matrix.square()).sum((0,1,2)).sqrt().clamp_min(.01)
        x=(design_matrix/rms).flatten(0,2)
        wx=(w*design_matrix/rms).flatten(0,2)
        gram=wx.T@x
        for base in ('native','simple','direct'):
            z=target(train,base).double().flatten()
            models[mode,base]=(rms,torch.linalg.solve(gram+.01*torch.eye(len(rms),device='cuda'),wx.T@z))
    rows=[]
    for role in ROLES:
        data=torch.load(CACHE/(role+'.pt')) if role!='fit' else train
        # Legal median split, with the cutoff learned from training windows.
        h=data['history_features'][:,: ,0]
        concentration=(h.square().sum(1).mean(-1)).sqrt()
        if role=='fit':
            sorted_energy,ix=concentration.sort()
            cutoff=sorted_energy[torch.searchsorted(p.cpu()[ix].cumsum(0),.5)].item()
        for mode in MODES:
            x=design(data['history_features'].cuda(),mode).double()
            for base in ('native','simple','direct'):
                rms,coef=models[mode,base]
                pred=((x/rms)@coef).float()
                truth=target(data,base)
                sign=truth.sign()*pred.abs()
                magnitude=pred.sign()*truth.abs()
                power=lambda v: v.square().sum(1)*UNIT**2
                oracle=power(truth)
                align=2*(pred*truth).sum(1)*UNIT**2
                baseline=(data['truth']-data[base]).cuda().square().mean((1,3,4))
                metrics=dict(mse=baseline,oracle=oracle,alignment=align,energy=power(pred),
                    known_sign_gain=oracle-power(truth-sign),known_magnitude_gain=oracle-power(truth-magnitude),
                    error_sign_fraction=((truth*pred)>0).float().mean(1))
                vals=torch.stack(list(metrics.values()),-1).cpu().numpy()
                for row,r,seq in zip(data['rows'],concentration,vals):
                    rows.extend(dict(split=role,**row,mode=mode,base=base,lead=t+1,
                        history_rms=float(r),upper_history_energy=bool(r>=cutoff),**dict(zip(metrics,v))) for t,v in enumerate(seq))
        print(role,flush=True)
    pd.DataFrame(rows).to_csv(ROOT/'probe.csv.gz',index=False)
    (ROOT/'probe_cutoff.txt').write_text(str(cutoff)+'\n')

if __name__=='__main__':
    main()
