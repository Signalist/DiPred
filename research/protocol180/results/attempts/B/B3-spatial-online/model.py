"""Supervised lag-resolved spatial residual readout, fitted on the policy's training histories."""
import torch
from torch.nn import functional as F
from research.protocol180.models import Regression

class Decoder(Regression):
    def features(self,h,b,anchor,state,k):
        direct=super().features(h,b,anchor,state,k)
        obs=anchor if self.task=='A' else h
        # Local time averages retain four positions within each actual block.
        signals=torch.cat([obs,b],1)
        signals=signals.reshape(len(h),4,4,5,32,64).mean(3).reshape(len(h),16,32,64)/.02
        mode=self.config['space']
        if mode=='local':
            maps=F.unfold(signals,kernel_size=3,padding=1).transpose(1,2)
        elif mode=='point':
            # Same size, same inputs and solve, nine local nonlinear response columns.
            maps=torch.cat([torch.tanh(signals/s)*s for s in (0.125,.25,.5,1,2,4,8,16,32)],1).flatten(2).transpose(1,2)
        else:
            y=torch.fft.fftfreq(32,device=h.device)[:,None]
            x=torch.fft.rfftfreq(64,device=h.device)[None,:]
            radius=(x*x+y*y).sqrt()
            # The Nyquist derivative of a real signal vanishes on its own axis.
            odd_x=1j*torch.where(x==.5,0.,x)/radius.clamp_min(1e-6)
            odd_y=1j*torch.where(y==-.5,0.,y)/radius.clamp_min(1e-6)
            masks=torch.stack([band*phase for band in (radius<=.0625,(radius>.0625)&(radius<=.1875),radius>.1875)
                               for phase in (torch.ones_like(radius),odd_x,odd_y)])
            spectra=torch.fft.rfft2(signals)
            maps=torch.fft.irfft2(spectra[:,:,None]*masks,s=(32,64)).flatten(1,2).flatten(2).transpose(1,2)
        return torch.cat([direct,maps.reshape(-1,144)],1)
