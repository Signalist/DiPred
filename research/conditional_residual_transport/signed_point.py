"""A legal context token predicts the direction of signed subpatch error."""
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F
from state_data import UNIT

ROOT = Path(__file__).resolve().parent

class SignedPoint(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(15,48,4,stride=4), nn.SiLU(),
            nn.Conv2d(48,32,3,padding=1,padding_mode='replicate'), nn.SiLU(),
            nn.Conv2d(32,32,1))
        self.decoder = nn.Conv2d(32,32,1)
        nn.init.zeros_(self.decoder.weight)
        nn.init.zeros_(self.decoder.bias)

    def encode(self,z):
        b = len(z)
        hist,ref,cor = z[:,2:].reshape(b,3,2,20,32,64).unbind(1)
        h = hist[:,:,[19,18,15,11]].flatten(1,2).unsqueeze(2).expand(-1,-1,20,-1,-1)
        prev = torch.cat((hist[:,:,-1:],ref[:,:,:-1]),2)
        t = torch.linspace(0,1,20,device=z.device)[None,None,:,None,None].expand(b,1,20,32,64)
        inp = torch.cat((h,ref,cor,ref-prev,t),1).transpose(1,2).reshape(-1,15,32,64)
        return self.encoder(inp).reshape(b,20,32,8,16)

    def decode(self,q):
        x = F.pixel_shuffle(self.decoder(q.flatten(0,1)),4)
        d = x - F.avg_pool2d(F.pad(x,(1,1,1,1),mode='replicate'),3,1)
        return UNIT*d.reshape(len(q),20,2,32,64).transpose(1,2)

    def forward(self,z):
        return self.decode(self.encode(z))

def load_point(arm,seed=42):
    if arm not in ('plain','contrast'):
        raise ValueError(arm)
    net = SignedPoint().cuda().eval()
    packet = torch.load(ROOT/f'signed_{arm}_{seed}.pt',map_location='cuda')
    net.load_state_dict(packet['weights'])
    return net
