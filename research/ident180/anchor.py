"""Retrained equal-capacity and fixed-weight information interventions on the initial H20."""
from research.transfer180.baseline import Extended,bank
from .common import *

MODES=('zero','mean','last','anomaly','shuffle','full')

class Anchor(Extended):
    def __init__(self,seed,mode,checkpoint=None,old=False):
        super().__init__('A','anchor',seed);self.mode=mode
        self.order=torch.from_numpy(np.random.default_rng(seed+5071).permutation(20)).cuda()
        if old:
            f=PARENT/'results/baseline/A/anchor'/str(seed);checkpoint=f/'model.pt'
            assert digest(checkpoint)==load(f/'fit.json')['weight']
        if checkpoint:self.net.load_state_dict(torch.load(checkpoint,map_location='cuda'))
    def delta(self,h,b,anchor,state,k,order=None):
        m=anchor.mean(2,keepdim=True)
        if self.mode=='mean':a=m.expand_as(anchor)
        elif self.mode=='global':a=m.mean((-2,-1),keepdim=True).expand_as(anchor)
        elif self.mode in ('edge','interior'):
            mask=torch.zeros_like(m[:,:1],dtype=torch.bool)
            mask[:,:,:,(0,-1),:]=True;mask[:,:,:,:,(0,-1)]=True
            if self.mode=='interior':mask=~mask
            a=torch.where(mask,m,self.net.mean[:,0]).expand_as(anchor)
        elif self.mode=='last':a=anchor[:,:,-1:].expand_as(anchor)
        elif self.mode=='zero':a=self.net.mean[:,0].expand_as(anchor)
        elif self.mode=='anomaly':a=anchor-m+self.net.mean[:,0]
        elif self.mode=='shuffle':
            a=anchor.index_select(2,self.order) if order is None else anchor.gather(2,order[:,None,:,None,None].expand_as(anchor))
        elif self.mode=='full':a=anchor
        else:raise ValueError(self.mode)
        return super().delta(h,b,a,state,k)

def fit(seed,mode,train,inner,calls):
    setup(seed);folder=parameters('A','fit_'+mode,seed);folder.mkdir(exist_ok=True,parents=True)
    net=Anchor(seed,mode);start=tick();torch.cuda.reset_peak_memory_stats()
    rng=np.random.default_rng(seed);shuf=np.random.default_rng(seed+902)
    opt=torch.optim.AdamW(net.net.parameters(),lr=.0002);best=float('inf');curve=[]
    def loss(panel,idx,orders=None):
        h,b,y,a,w=[v[idx] for v in panel]
        order=None if orders is None else torch.as_tensor(orders[np.asarray(idx)//9],device='cuda')
        z=b+net.delta(h,b,a,None,0,order)
        return ((z-y).square().mean((1,2,3,4))*w).mean()
    for epoch in range(73):
        if epoch:
            orders=np.stack([shuf.permutation(20) for _ in range(len(train[0])//9)]) if mode=='shuffle' else None
            for ix in np.array_split(rng.permutation(len(train[0])),27):
                l=loss(train,ix,orders);opt.zero_grad(set_to_none=True);l.backward()
                torch.nn.utils.clip_grad_norm_(net.net.parameters(),2);opt.step()
        if epoch%12==0:
            with torch.no_grad():v=np.mean([loss(inner,ix).item() for ix in np.array_split(np.arange(len(inner[0])),9)])
            curve.append(dict(epoch=epoch,inner=v))
            if v<best:best=v;torch.save(net.net.state_dict(),folder/'model.pt')
    save(folder/'fit.json',dict(curve=curve,seed=seed,mode=mode,weight=digest(folder/'model.pt'),
        **cost(start,calls,updates=1944,train_blocks=23328,trainable=sum(p.numel() for p in net.net.parameters()))))

def train(seeds,modes):
    tr,n=bank('A','train');inn,m=bank('A','inner')
    for seed in seeds:
        for mode in modes:
            if (parameters('A','fit_'+mode,seed)/'fit.json').exists():continue
            fit(seed,mode,tr,inn,n+m);print('fit',seed,mode,flush=True)

if __name__=='__main__':
    import sys
    train([int(v) for v in sys.argv[1].split(',')],sys.argv[2].split(','))
