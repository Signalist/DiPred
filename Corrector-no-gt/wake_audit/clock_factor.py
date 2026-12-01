"""A 2×2 donor-clock intervention, using identical eligible training endpoints in every cell."""
import numpy as np
import pandas as pd
import torch
from complement.data import records,storage,WEIGHTS
from .engines import ROOT
from .evaluate import moments,configure
from .intervene import CLOCK


class Donors:
    def __init__(self,path,steps=CLOCK,end=None,device='cuda'):
        self.lib=torch.load(path,map_location=device)
        self.device=device
        # The intersection of donor support for all 20-frame prefixes and evaluated horizons.
        self.end=torch.arange(19*16,3990-200*16,8,device=device) if end is None else end.to(device)
        self.desc={}
        for step in steps:
            ix=self.end[:,None]+torch.arange(-19,1,device=device)*step
            c=self.lib['codes'][:,ix].float()
            self.desc[step]=c.reshape(len(c),len(ix),4,5,24).mean(3).flatten(2).flatten(0,1)
    def match(self,x,step):
        z=x.transpose(1,2).flatten(2);lib=self.lib
        scale=z.square().mean((1,2)).sqrt().clamp_min(1e-8)
        q=((z/scale[:,None,None]-lib['mu']) @ lib['basis']).reshape(len(x),4,5,24).mean(2).flatten(1)
        ds=scale.log()[:,None]-lib['scale'].log()[None]
        d=torch.cdist(q,self.desc[step]).square().reshape(len(x),len(lib['files']),-1)/(4*4096)+1.8*ds[:,:,None].square()
        val,idx=d.flatten(1).topk(24,largest=False)
        weight=torch.softmax(-2*(val-val[:,:1])/(val[:,-1:]-val[:,:1]).clamp_min(.0001),1)
        return idx//len(self.end),self.end[idx%len(self.end)],weight,scale
    def issue(self,neighbors,step,H):
        f,end,w,scale=neighbors;lib=self.lib
        ts=end[:,:,None]+step*torch.arange(1,H+1,device=self.device)
        seq=(lib['codes'][f[:,:,None],ts].float()*w[:,:,None,None]).sum(1)
        a=(lib['mu']+seq@lib['basis'].T)*scale[:,None,None]
        return a.reshape(len(a),H,2,32,64).transpose(1,2)

def run(tag):
    configure('cuda');bank=Donors(WEIGHTS/'analog_forced.pt');out=[]
    for r in records(tag):
        v=torch.from_numpy(np.array(np.load(storage(r),mmap_mode='r'))).cuda()
        for stride in CLOCK:
            H=max(200,20*int(np.ceil(800/(20*stride))))
            origins=(400,700)
            x=torch.stack([v[:,o-19*stride:o+1:stride] for o in origins])
            y=torch.stack([v[:,o+stride:o+(H+1)*stride:stride] for o in origins])
            for hist,hs in [('index',1),('physical',stride)]:
                nn=bank.match(x,hs)
                for future,fs in [('index',1),('physical',stride)]:
                    pred=bank.issue(nn,fs,H)
                    for span,idx in [('frame200',np.arange(1,201)),('tail200',np.arange(161,201)),('common_4s',np.arange(16,801,16)//stride)]:
                        at=torch.tensor(idx-1,device=x.device)
                        mat=moments(x,y.index_select(2,at),pred.index_select(2,at))
                        for o,(m,t,a,c,dc,dcc) in zip(origins,mat):
                            out.append(dict(cohort=tag,file=r['file'],condition=r['re'],origin=o,stride=stride,
                                history=hist,future=future,span=span,mse=m,truth=t,change=a,cross=c,change_dc=dc,cross_dc=dcc,
                                donors=len(bank.end)*len(bank.lib['files']),nearest_distance_scope='source only'))
    df=pd.DataFrame(out)
    base=df[df.stride==1].groupby(['file','origin','span']).mse
    assert np.max(base.max()-base.min())<1e-9
    df.to_csv(ROOT/'results'/f'clock_{tag}.csv.gz',index=False)
    print(tag,len(df),'fixed source endpoints',len(bank.end)*len(bank.lib['files']),flush=True)

if __name__=='__main__':
    import sys
    run(sys.argv[1])
