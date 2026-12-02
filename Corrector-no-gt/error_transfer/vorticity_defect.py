"""Velocity corrections from finite-lag transport defects of the current forecast."""
import math

import torch
import torch.nn.functional as F

from .observed_transport import fit_motion, trace_grids


class VorticityDefect:
    def __init__(self):
        y,x=torch.meshgrid(torch.arange(32,device="cuda"),torch.arange(64,device="cuda"),indexing="ij")
        self.grid=torch.stack([2*x/63-1,2*y/31-1],-1).float()
        self.leads=torch.arange(20,device="cuda")
        ky=2*math.pi*torch.fft.fftfreq(64,device="cuda")[:,None]
        kx=2*math.pi*torch.fft.rfftfreq(128,device="cuda")[None]
        k2=ky.square()+kx.square()
        self.inverse=torch.stack([-1j*ky.expand_as(k2),-1j*kx.expand_as(k2)]) / k2.clamp_min(1.e-12)
        # Measured grid y decreases along the row dimension. A conservative
        # half-cell high-frequency attenuation reduces differencing noise.
        self.inverse *= torch.exp(-.25*k2)
        self.dt_over_dx=.02/.003421664

    def curl(self,seq):
        u,v=seq[:,0],seq[:,1]
        u=F.pad(u,(0,0,1,1),mode="replicate")
        v=F.pad(v,(1,1,0,0),mode="replicate")
        return .5*(u[:,:,2:]-u[:,:,:-2]+v[:,:,:,2:]-v[:,:,:,:-2])

    def velocity(self,w):
        # Free-space approximation on a doubled zero-padded domain. Both
        # components have the original physical velocity units.
        w=F.pad(w,(32,32,16,16))
        spec=torch.fft.rfft2(w)[:,None]*self.inverse[None,:,None]
        return torch.fft.irfft2(spec,s=(64,128))[:,:,:,16:48,32:96]

    def begin(self,x,mode):
        self.traces = None
        if mode.startswith("vortex_observed"):
            flow = fit_motion(x,self.grid,self.dt_over_dx,mode=="vortex_observed_unordered")
            self.traces = trace_grids(flow,self.grid)
        elif mode=="vortex_measured_mean":
            flow=x.mean(2)*self.dt_over_dx
            flow[:,1]=-flow[:,1]
            self.traces=trace_grids(flow,self.grid)

    def fields(self,h,p,mode):
        mu=p.mean(2,keepdim=True)
        z=torch.cat((h,p),2)-mu
        if mode in ('vortex_unordered','vortex_observed_unordered'):
            z=torch.cat((z[:,:,:20].sort(2).values,z[:,:,20:].sort(2).values),2)
        w=self.curl(z)
        flow=mu.squeeze(2).clone()
        flow[:,0]*=2*self.dt_over_dx/63
        flow[:,1]*=-2*self.dt_over_dx/31
        displacement=flow.permute(0,2,3,1)
        target=w[:,20:]
        defects=[]
        for lag in (1,4,8):
            previous=w.index_select(1,self.leads+20-lag)
            if self.traces is not None:
                pos,valid=self.traces[lag]
                moved=F.grid_sample(previous,pos,padding_mode="border",align_corners=True)
                transported=torch.where(valid,moved,target)
            elif mode=='vortex_eulerian':
                transported=previous
            else:
                sign=1 if mode=='vortex_reverse_flow' else -1
                grid=self.grid[None]+sign*lag*displacement
                valid=(grid.abs().amax(-1)<=1)[:,None]
                transported=F.grid_sample(previous,grid,padding_mode="border",align_corners=True)
                transported=torch.where(valid,transported,target)
            defects.append(transported-target)
        delta=self.velocity(torch.cat(defects,1))
        return list(delta.split(20,dim=2))
