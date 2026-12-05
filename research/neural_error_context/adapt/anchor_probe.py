"""Preissue diagnostic for supervised H relative to empirical history under short real holdout."""
import argparse,json
import pandas as pd
import torch
from torch.nn import functional as F
from adapt_model import Context,ROOT
from adapt_train import prepare
from history import features,risk_logits
from fit_state import device

def discrepancy(ctx,x):
    # The auxiliary history network has a fixed tensor shape. Pad its first observed frame at each cut.
    # Native DiPred is never invoked on these short prefixes.
    support=[]
    for cut in (10,12):
        past=x[:,:,:cut];padded=torch.cat((past[:,:,:1].expand(-1,-1,20-cut,-1,-1),past),2)
        f=features(padded);_,s,m,paths,err=f
        h=ctx.history.from_features(f)[:,:,:8];emp=(m+s[:,:,None]*(risk_logits(err).softmax(2)*paths).sum(2))[:,:,:8]
        d=emp-h;e=x[:,:,cut:cut+8]-h
        terms=torch.stack((d*e,d.square(),e.square()),2)
        support.append(torch.stack([terms[:,:,:,a:b].mean(3) for a,b in ((0,2),(2,5),(5,8))],3))
    z=torch.stack(support).mean(0)
    # Small spatial neighborhoods plus global shrink; observable squared-velocity dimensions retained.
    n,c,k,t,ht,w=z.shape
    p=F.avg_pool2d(z.reshape(-1,1,ht,w),(4,8)).reshape(n,c,k,t,ht//4,w//8)
    return p+.03*p.mean((-2,-1),keepdim=True)

@torch.no_grad()
def pred(h,emp,p):
    C,E,R=p.unbind(2)
    alpha=2*((C/(E+.03*R+1e-12))/2).tanh()
    idx=torch.tensor([0]*2+[1]*3+[2]*15,device=h.device)
    a=alpha.index_select(2,idx).repeat_interleave(4,3).repeat_interleave(8,4)
    return h+a*(emp-h),a
@torch.inference_mode()
def main():
    device();ctx=Context();records=[]
    for role in ('fit','source_selection'):
        pack=prepare(role)
        stored=[]
        for i in range(0,len(pack['x']),6):
            sl=slice(i,i+6);x=pack['x'][sl];y=pack['y'][sl];h=pack['common'][3][sl];emp=pack['common'][4][sl]
            p=discrepancy(ctx,x);stored.append(p);z,alpha=pred(h,emp,p)
            ms=lambda x:x.square().mean((1,2,3,4))
            vals=dict(h=ms(y-h),emp=ms(y-emp),simple=ms(y-z),gain=alpha.mean((1,2,3,4)))
            arr=torch.stack(list(vals.values()),1).cpu().numpy()
            records.extend(dict(role=role,**r,**dict(zip(vals,vv))) for r,vv in zip(pack['rows'][sl],arr))
        from adapt_train import TMP
        torch.save(torch.cat(stored).cpu(),TMP/role/'anchor_support.pt')
    d=pd.DataFrame(records);d.to_csv(ROOT/'anchor_probe.csv.gz',index=False)
    print(d.groupby(['role','file'])[list(vals)].mean().groupby('role').mean().to_string())
if __name__=='__main__':main()
