"""Physical MSE components evaluated only on released fields; the source plane is shared by every arm."""
import torch


def components(x,y,v,basis,last_truth,last_prediction):
    # All quantities use squared physical velocity with both components and 2048 sites equally weighted.
    prefix=x.mean(2,keepdim=True)
    def coord(a):
        return ((a-prefix).transpose(1,2).flatten(2)@basis)/64
    p,z=coord(v),coord(y)
    rp,rz=p.norm(dim=-1),z.norm(dim=-1)
    radial=(rp-rz).square().mean(1)
    angular=(2*(rp*rz-(p*z).sum(-1))).mean(1)
    total=(v-y).square().mean((1,2,3,4))
    outside=total-(p-z).square().sum(-1).mean(1)
    jump=((v[:,:,0]-last_prediction)-(y[:,:,0]-last_truth)).square().mean((1,2,3))
    # Parseval weights for the one-sided real FFT along the 64-site dimension.
    power=torch.fft.rfft2(v-y,norm='ortho').abs().square().mean((1,2))
    ky=torch.fft.fftfreq(32,device=v.device)*32
    kx=torch.arange(33,device=v.device)
    mask=(4*ky[:,None].square()+kx[None].square())>=64
    mult=torch.ones(33,device=v.device)*2;mult[0]=1;mult[-1]=1
    high=(power*(mask*mult)[None]).sum((1,2))/2048
    fields=torch.stack((radial,angular,outside,jump,high),1).cpu().numpy()
    return [dict(zip(('plane_radius','plane_angle','outside_plane','jump_mse','high_k_mse'),map(float,row))) for row in fields]
