"""Hold physical X,Y fixed; change only q spatial/temporal phase at matched per-site RMS."""
import json
import numpy as np
import pandas as pd
from risk_net import HERE,torch,F
from issue_rel import from_freeze
from trend_net import TrendMix
from train_rel import batch
from fit_state import device

@torch.inference_mode()
def main():
    device()
    x,q,y,meta=batch('source_selection');d=pd.DataFrame(meta)
    m=x.mean(2,keepdim=True);history=(x-m).square().mean((1,2,3,4)).sqrt().cpu().numpy()
    lookup=[]
    for i,r in d.iterrows():
        ok=(d.file!=r.file)&(d.re==r.re)
        ids=np.flatnonzero(ok.to_numpy());lookup.append(int(ids[np.abs(np.log(history[ids]/history[i])).argmin()]))
    gross=q-m
    donor=(q[lookup]-m[lookup]).flip(2)
    # High-frequency phase mismatch changes trajectory geometry while preserving each site's
    # physical component-wise 20-frame RMS to floating tolerance (both nearly zero excepted).
    new=donor*(gross.square().mean(2,keepdim=True)/(donor.square().mean(2,keepdim=True)+1e-20)).sqrt()
    perm=torch.Generator(device='cuda').manual_seed(9911)
    mask=F.interpolate(torch.rand(len(x),1,8,16,device='cuda',generator=perm),size=x.shape[-2:],mode='nearest')[:,:,None]
    models={'initial_source_selected':from_freeze(42),'risk':from_freeze(42,'risk')}
    lock=json.loads((HERE/'trend_issuance.json').read_text());tag=lock['source_selected']
    net=TrendMix(tag).cuda().eval();net.load_state_dict(torch.load(HERE/lock['models'][tag+'_42']['filename'])['weights'])
    models['trend_source_selected']=net
    if (HERE/'anchor_issuance.json').exists():
        from anchored_risk import AnchoredRisk
        la=json.loads((HERE/'anchor_issuance.json').read_text());at=la['source_selected']
        net=AnchoredRisk(at).cuda().eval();net.load_state_dict(torch.load(HERE/la['models'][at+'_42']['filename'])['weights'])
        models['anchor_source_selected']=net
    if (HERE/'phase_issuance.json').exists():
        models['phase_source_selected']=from_freeze(42,family='phase')
        models['phase_blind']=from_freeze(42,'phase_blind','phase')
    result=[]
    for p in (0,.25,.5,1):
        bad=mask<p
        qq=m+torch.where(bad,new,gross)
        for j in range(0,len(x),4):
            sl=slice(j,j+4)
            for name,n in models.items():
                arr=n(x[sl],qq[sl],True);pred,w,alpha=arr[:3]
                hist=m[sl]+(arr[3] if len(arr)>3 else alpha*(x[sl,:,-1:]-m[sl]))
                true=y[sl]-hist;issued=qq[sl]-hist
                def av(a):return a.flatten(1).mean(1)
                hit=bad[sl].expand_as(pred)
                # Record unnormalized per-window mass and affected area for valid aggregation.
                cols=[av((pred-y[sl]).square()),av((qq[sl]-y[sl]).square()),av(true.square()),av(w),
                      av(true*issued),av(issued.square()),av(hit.float()),av(w*hit),
                      av(w*(~hit)),av((pred-y[sl]).square()*hit),av((qq[sl]-y[sl]).square()*hit),
                      av(w*issued*true),av((w*issued).square())]
                for k,a in enumerate(torch.stack(cols,1).cpu().tolist()):
                    result.append(dict(**meta[j+k],model=name,fraction=p,donor=meta[lookup[j+k]]['file'],
                        **dict(zip(['p_mse','q_mse','h_mse','q_trust','cross','disagreement','mask_mass','affected_trust_mass',
                                    'clean_trust_mass','affected_mse_mass','affected_q_mse_mass','alignment','power'],a))))
    tab=pd.DataFrame(result);tab.to_csv(HERE/'phase_swap_windows.csv.gz',index=False)
    g=tab.groupby(['model','fraction','file']).mean(numeric_only=True).groupby(level=[0,1]).mean()
    g['trust_affected']=g.affected_trust_mass/g.mask_mass.replace(0,np.nan)
    g['trust_clean']=g.clean_trust_mass/(1-g.mask_mass).replace(0,np.nan)
    g.to_csv(HERE/'phase_swap_summary.csv')
if __name__=='__main__':main()
