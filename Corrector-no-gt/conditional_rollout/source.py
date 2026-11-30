"""Source phase harmonics and an observable memory of the prefix's error against that physical reference."""
import json
import numpy as np
import torch
import torch.nn.functional as F
from .data import WEIGHTS,OUT,array,dataset,save
from .memory import WakeMemory,load_bank,flatten,unflatten,phases
from .rate import predicted_rate

def fit_shapes():
    rows=dataset('fit');bank=load_bank();parts=[]
    for i,n in enumerate(bank['files']):
        records=[r for r in rows if r['file']==n]
        a=flatten(torch.cat([array(records,'x'),array(records,'y')],2))/bank['speed'][i]-bank['mean'][i]
        basis=bank['basis'][i]; proj=a@basis; phi=phases(proj/bank['sig'][i])
        residual=a-proj@basis.T
        q=torch.stack([v for k in (1,2,3) for v in ((k*phi).cos(),(k*phi).sin())],-1).flatten(0,1)
        coef=torch.linalg.solve(q.T@q+torch.eye(6,device='cuda'),q.T@residual.flatten(0,1))
        parts.append(coef)
    torch.save(torch.stack(parts).cpu(),WEIGHTS/'harmonics.pt')

def assets():
    bank=load_bank();bank['harmonics']=torch.load(WEIGHTS/'harmonics.pt',map_location='cuda')
    return bank,json.loads((WEIGHTS/'rate.json').read_text())

class Reference(WakeMemory):
    def __init__(self,x,bank,rate,exclude=None):
        super().__init__(x,bank,exclude,0.)
        # Use the exact leave-one-record-out regression in all subsequent fitting stages.
        self.bias=predicted_rate(self,rate)
        if exclude:
            for i,n in enumerate(exclude):
                if n in rate['folds']:
                    self.bias[i]=predicted_rate(self,rate['folds'][n])[i]
        ds=(self.speed[:,None].log()-bank['speed'][None].log()).abs()
        if exclude:
            for i,n in enumerate(exclude):
                if n in bank['files']:ds[i,bank['files'].index(n)]=float('inf')
        self.harmonics=bank['harmonics'][ds.topk(3,largest=False).indices]
        cfg=json.loads((WEIGHTS/'clock.json').read_text())
        self.support=((1.25*cfg['cutoff']-self.misfit)/(.25*cfg['cutoff'])).clamp(0,1)
    def basis_fields(self,leads):
        lead=leads.float()
        m=((lead-80)/120).clamp(0,1)
        n=((lead-200)/200).clamp(0,1)
        bias=self.bias[:,0:1]+(self.bias[:,1:2]-self.bias[:,0:1])*m+(self.bias[:,2:3]-self.bias[:,1:2])*n
        ang=self.end[:,:,None]+self.rate[:,:,None]*(lead[None,None]+(lead+9.5)[None,None]*bias[:,None])
        a=torch.stack([ang.cos(),ang.sin()],-1)
        fundamental=self.combine(self.radius[:,:,None,None]*a)
        groups=[]
        for i in (0,1,2):
            angle=(i+1)*ang
            q=torch.stack([angle.cos(),angle.sin()],-1)
            f=q@self.harmonics[:,:,(2*i):(2*i+2)]
            groups.append(unflatten((f*self.w[:,:,None,None]).sum(1)*self.speed[:,None,None]))
        return [fundamental+groups[0],groups[1],groups[2]]
    def clock_field(self,leads,damping):
        groups=self.basis_fields(leads)
        index=((leads.long()-1)//20).clamp(0,len(damping)-1)
        amp=damping[index] if leads.min()>=1 else torch.ones(len(leads),3,device=leads.device)
        return self.ref+sum(f*amp[:,j][None,None,:,None,None] for j,f in enumerate(groups))
    def prefix_memory(self,damping,mode='ordered'):
        leads=torch.arange(-19,1,device=self.x.device)
        e=self.x-self.clock_field(leads,damping)
        if mode=='reverse_prefix': e=e.flip(2)
        if mode=='shuffle_prefix':e=e[:,:,[7,14,1,18,5,12,3,16,9,0,17,4,13,8,19,2,11,6,15,10]]
        tau=leads+9.5; rate=(self.rate*self.w).sum(1)
        avg=e.mean(2);slope=(e*tau[None,None,:,None,None]).sum(2)/tau.square().sum()/rate[:,None,None,None]
        fields=[]
        for v in (avg,slope):
            low=F.avg_pool2d(F.pad(v,(1,1,1,1),mode='replicate'),3,1)
            fields.extend([low,v-low])
        return torch.stack(fields,2).flatten(3)
    def phase_design(self,leads):
        rate=(self.rate*self.w).sum(1)*(1+self.bias[:,1])
        ang=(leads[None]+9.5)*rate[:,None]
        return torch.stack([torch.ones_like(ang),ang.cos(),ang.sin()],2)

def source_parts():
    rows=dataset('fit');bank,rate=assets()
    for j in range(0,len(rows),4):
        part=rows[j:j+4];y=torch.cat([array(part,'x'),array(part,'y')],2)
        for s in (0,160,400,680):
            m=Reference(y[:,:,s:s+20],bank,rate,[r['file'] for r in part])
            yield m,y[:,:,s+20:],part,s

def fit_damping():
    xx=torch.zeros(60,3,3,device='cuda',dtype=torch.float64)
    xy=torch.zeros(60,3,device='cuda',dtype=torch.float64)
    for m,truth,_,_ in source_parts():
        for t in range(0,truth.shape[2],100):
            length=min(100,truth.shape[2]-t); leads=torch.arange(t+1,t+length+1,device='cuda')
            g=m.basis_fields(leads);n=len(truth);k=length//20
            f=torch.stack(g,-1).transpose(1,2).reshape(n,k,-1,3)
            target=(truth[:,:,t:t+length]-m.ref).transpose(1,2).reshape(n,k,-1,1)
            denom=m.speed[:,None,None,None].square()*f.shape[2]
            xx[t//20:t//20+k]+=((f.transpose(-1,-2)@f)/denom).double().sum(0)
            xy[t//20:t//20+k]+=((f.transpose(-1,-2)@target)/denom).squeeze(-1).double().sum(0)
    damp=[]
    for j in range(60):
        seg=slice(max(0,j-2),j+3);v=xx[seg].sum(0)
        damp.append(torch.linalg.solve(v+.001*torch.diag(v.diag().clamp_min(1e-8)),xy[seg].sum(0)).clamp(0,1.25))
    damping=torch.stack(damp).float()
    save(WEIGHTS/'damping.json',damping.tolist())

KNOTS=(10,40,90,160,300,550,900,1200)
def knots(leads):
    x=torch.tensor(KNOTS,device=leads.device,dtype=torch.float)
    right=torch.searchsorted(x,leads.contiguous().float()).clamp(1,len(x)-1);left=right-1
    g=((leads-x[left])/(x[right]-x[left])).clamp(0,1)
    return left,right,g

def fit_memory():
    damping=torch.tensor(json.loads((WEIGHTS/'damping.json').read_text()),device='cuda')
    # Regression on four physical fields and three temporal basis coordinates per lead knot.
    degree=12*len(KNOTS)
    xx=torch.zeros(2,degree,degree,dtype=torch.float64,device='cuda')
    xy=torch.zeros(2,degree,dtype=torch.float64,device='cuda')
    for m,y,_,_ in source_parts():
        fields=m.prefix_memory(damping)/m.speed[:,None,None,None]; gram=fields@fields.transpose(-1,-2)/fields.shape[-1]
        for t in range(0,y.shape[2],100):
            length=min(100,y.shape[2]-t);lead=torch.arange(t+1,t+length+1,device='cuda')
            target=(y[:,:,t:t+length]-m.clock_field(lead,damping))/m.speed[:,None,None,None,None]
            cross=(target.flatten(3)@fields.transpose(-1,-2))/fields.shape[-1]
            f=m.phase_design(lead)
            l,r,a=knots(lead);nodes=torch.zeros(length,len(KNOTS),device='cuda')
            nodes.scatter_add_(1,l[:,None],(1-a)[:,None]);nodes.scatter_add_(1,r[:,None],a[:,None])
            design=(nodes[None,:,:,None]*f[:,:,None]).flatten(2)
            prod=design.transpose(1,2)@design
            xx+=torch.einsum('nij,ncab->ciajb',prod,gram).reshape(2,degree,degree).double()
            xy+=torch.einsum('nti,ncta->cia',design,cross).reshape(2,degree).double()
    out={}
    for name,inds in [('ordered',list(range(degree))),('level',[i for i in range(degree) if i%4<2])]:
        mat=xx[:,inds][:,:,inds];v=xy[:,inds]
        penalty=.008*mat.diagonal(dim1=-2,dim2=-1).clamp_min(.01)
        k=torch.zeros(2,degree,dtype=torch.float64,device='cuda')
        k[:,inds]=torch.linalg.solve(mat+torch.diag_embed(penalty),v)
        out[name]=k.reshape(2,len(KNOTS),3,4).float().tolist()
    save(WEIGHTS/'prefix_response.json',out)

class Adapted(Reference):
    def __init__(self,x,bank,rate,damping,response,exclude=None,mode='ordered'):
        super().__init__(x,bank,rate,exclude)
        self.damp=damping
        self.response=response['level' if mode=='level' else 'ordered']
        self.memory=self.prefix_memory(damping,mode)
    def forecast(self,lead):
        left,right,a=knots(lead)
        k=self.response[:,left]*(1-a)[None,:,None,None]+self.response[:,right]*a[None,:,None,None]
        design=self.phase_design(lead)
        gain=torch.einsum('ctij,nti->nctj',k,design)
        residual=(gain@self.memory).reshape(len(gain),2,len(lead),32,64)
        return self.clock_field(lead,self.damp),residual

def tensors():
    bank,rate=assets()
    damping=torch.tensor(json.loads((WEIGHTS/'damping.json').read_text()),device='cuda')
    response={k:torch.tensor(v,device='cuda') for k,v in json.loads((WEIGHTS/'prefix_response.json').read_text()).items()}
    return bank,rate,damping,response

if __name__=='__main__':
    with torch.no_grad():
        fit_shapes();fit_damping();fit_memory()
