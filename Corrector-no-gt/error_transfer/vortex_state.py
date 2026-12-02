"""Transport a physical two-channel error state and rebase it at each frozen strong forecast."""
import math

import torch
from torch import nn
import torch.nn.functional as F


def derivatives(z):
    b,c,t,ny,nx=z.shape
    a=F.pad(z.reshape(b,c*t,ny,nx),(1,1,1,1),mode="replicate").reshape(b,c,t,ny+2,nx+2)
    dx=.5*(a[:,:,:,1:-1,2:]-a[:,:,:,1:-1,:-2])
    dr=.5*(a[:,:,:,2:,1:-1]-a[:,:,:,:-2,1:-1])
    return torch.stack((dx[:,1]+dr[:,0],dx[:,0]-dr[:,1]),1)


class VortexState(nn.Module):
    def __init__(self):
        super().__init__()
        self.initial=nn.Sequential(nn.Conv2d(8,16,3,padding=1),nn.SiLU(),nn.Conv2d(16,2,3,padding=1))
        self.features=nn.Sequential(nn.Conv2d(22,24,3,padding=1),nn.SiLU(),nn.Conv2d(24,24,3,padding=1),nn.SiLU())
        self.motion=nn.Conv2d(24,2,1)
        self.gains=nn.Conv2d(24,8,1)
        self.innovation=nn.Conv2d(10,2,3,padding=1)
        for layer in (self.initial[-1],self.motion,self.gains,self.innovation):
            nn.init.zeros_(layer.bias)
            nn.init.normal_(layer.weight,std=.008)
        yy,xx=torch.meshgrid(torch.linspace(-1,1,32),torch.linspace(-1,1,64),indexing="ij")
        self.register_buffer("grid",torch.stack((xx,yy),-1))
        self.register_buffer("unit",torch.tensor([2/63,2/31]).view(1,2,1,1))
        ky=2*math.pi*torch.fft.fftfreq(64)[:,None]
        kx=2*math.pi*torch.fft.rfftfreq(128)[None]
        k2=ky.square()+kx.square()
        matrix=torch.stack((ky.expand_as(k2),kx.expand_as(k2),kx.expand_as(k2),-ky.expand_as(k2))).reshape(2,2,64,65)
        self.register_buffer("inverse",-1j*matrix*torch.exp(-.25*k2)/k2.clamp_min(1e-12))

    def velocity(self,z):
        spec=torch.fft.rfft2(F.pad(z,(32,32,16,16)))
        vec=torch.einsum("bctyx,icyx->bityx",spec,self.inverse)
        return torch.fft.irfft2(vec,s=(64,128))[:,:,:,16:48,32:96]

    def advect(self,z,velocity,leads):
        n=len(z)
        grid=self.grid[None,None]-(velocity*self.unit).permute(0,2,3,1)[:,None]*leads[None,:,None,None,None]
        samples=z[:,None].expand(-1,len(leads),-1,-1,-1).reshape(-1,2,32,64)
        moved=F.grid_sample(samples,grid.reshape(-1,32,64,2),padding_mode="border",align_corners=True)
        return moved.reshape(n,len(leads),2,32,64).transpose(1,2), (grid.abs().amax(-1)<=1)[:,None]

    def prepare(self,x,mode):
        mu=x.mean(2,keepdim=True)
        ac=(x-mu).square().mean((2,3,4),keepdim=True).sqrt().clamp_min(.001)
        norm=(x-mu).square().mean((1,2,3,4),keepdim=True).sqrt().clamp_min(.002)
        observed=(x-mu)/norm
        if mode=="unordered":
            observed=observed.sort(2).values
        g=derivatives(observed)
        vel=mu[:,:,0].clone()*(.02/.003421664)
        vel=torch.stack((vel[:,0],-vel[:,1]),1).clamp(-4,4)
        moved,_=self.advect(g[:,:,-5],vel,vel.new_tensor([4]))
        forcing=(g[:,:,-1]-moved[:,:,0])/4
        tail=g[:,:,-2:].mean(2)
        state=tail+.2*self.initial(torch.cat((tail,g[:,:,-6:-2].mean(2),forcing,vel),1)).tanh()
        return dict(mean=mu,norm=norm,ac=ac,velocity=vel,state=state,forcing=forcing,observed=observed,
                    observed_derivatives=g)

    def forward(self,ctx,state,h,b,p,t,mode,action="full"):
        norm=ctx["norm"]
        mean=ctx["mean"]
        inputs=[(a-mean)/norm for a in (h,b,p)]
        if mode=="unordered" or action=="erase_order":
            inputs=[v.sort(2).values for v in inputs]
        if mode=="initial_only" and t>0:
            inputs=[ctx["observed"]]*3
        gh,gb,gp=[derivatives(a) for a in inputs]
        if mode=="reset" or action=="reset":
            state=gh[:,:,-1]
        one=state.new_ones(len(h),1,32,64)
        leads=torch.arange(1,6,device=h.device,dtype=h.dtype)
        hs=gh[:,:,-1]
        prev=gh[:,:,-6]
        velocity=ctx["velocity"]
        first_moved,_=self.advect(prev,velocity,leads[-1:])
        source=(hs-first_moved[:,:,0])/5
        corrections=[]
        for j in range(4):
            gp5=gp[:,:,5*j:5*j+5]
            gb5=gb[:,:,5*j:5*j+5]
            start=gp5[:,:,0]
            end=gp5[:,:,-1]
            if mode=="independent":
                state=hs if j==0 else gp[:,:,5*j-1]
            # Each new proposed field defines a fresh error reference. The
            # carried quantity is a physical curl/divergence anomaly about X0.
            feat=torch.cat((state,start,end-start,gb5.mean(2)-gp5.mean(2),source,ctx["forcing"],
                            velocity,hs,inputs[2][:,:,5*j],inputs[1][:,:,5*j]-inputs[2][:,:,5*j],
                            one*((t+5*j+2.5)/(80+t+5*j+2.5)),one*(j/3)),1)
            encoded=self.features(feat.clamp(-8,8))
            flow=(velocity+self.motion(encoded).tanh()).clamp(-5,5)
            transported,inside=self.advect(state,flow,leads)
            defect=(transported-gp5)*inside
            base_gap=gb5-gp5
            gates=self.gains(encoded).reshape(len(h),4,2,1,32,64)
            retain=torch.sigmoid(gates[:,0]-.65)
            if mode=="constant_carry" or action=="constant_carry":
                retain=retain*0+.34
            # Predict unresolved forcing from source information and current
            # forecast changes; none of these terms is a measured residual.
            q=(gates[:,1].tanh()*source[:,:,None]+gates[:,2].tanh()*ctx["forcing"][:,:,None])
            q=q*leads[None,None,:,None,None]
            drive=torch.cat((defect,base_gap,gp5-start[:,:,None],source[:,:,None].expand_as(gp5),
                             ctx["forcing"][:,:,None].expand_as(gp5)),1)
            fine=self.innovation(drive.transpose(1,2).reshape(-1,10,32,64))
            fine=fine.reshape(len(h),5,2,32,64).transpose(1,2)
            residual=2*torch.tanh((retain*defect+q+gates[:,3].tanh()*base_gap+.25*fine)/2)
            state=end+residual[:,:,-1]
            corrections.append(residual)
        z=torch.cat(corrections,2)
        self.state_delta=z-z.mean(2,keepdim=True)
        delta=self.velocity(self.state_delta)*norm
        delta=delta-delta.mean(2,keepdim=True)
        if action in ("plus","minus","energy"):
            wave=p-p.mean(2,keepdim=True)
            den=wave.square().sum((2,3,4),keepdim=True).clamp_min(1e-15)
            u=delta-wave*(delta*wave).sum((2,3,4),keepdim=True)/den
            if action=="energy":delta=wave*((1+u.square().sum((2,3,4),keepdim=True)/den).sqrt()-1)
            else:delta=u if action=="plus" else -u
        return state,delta

    def state_loss(self,y,p,ctx):
        error=(y-p)/ctx["norm"]
        truth=derivatives(error-error.mean(2,keepdim=True))
        return F.smooth_l1_loss(self.state_delta,truth,beta=.3)
