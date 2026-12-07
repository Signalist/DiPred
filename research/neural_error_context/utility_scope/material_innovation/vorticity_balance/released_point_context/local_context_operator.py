"""A neural readout with a small per-window fit to lawful observed prediction errors."""
import torch
from torch import nn
from torch.nn import functional as F

SCALE = .10
ARMS = ("solve_aligned","moment_aligned","solve_mismatch","solve_blank")
CUTS = (8,12,16)


def pool(t):
    return F.avg_pool3d(t, (1,4,4))


def local_features(prefix, forecast, contrast):
    recent = prefix[:,:,-1:]
    past_motion = (recent-prefix[:,:,-5:-4]).expand_as(forecast)
    step = torch.diff(forecast, dim=2, prepend=recent)
    fields = torch.cat((forecast-recent,forecast-contrast,step,past_motion),dim=1)
    return (pool(fields)/SCALE).asinh()


@torch.no_grad()
def observed_features(x, helper):
    inputs, values = [],[]
    for t in CUTS:
        past = x[:,:,:t].contiguous()
        point, alternatives = helper.forecasts(past)
        target = x[:,:,t:t+4]
        assert point.shape==target.shape
        inputs.append(local_features(past,point,alternatives[:,:,0]))
        values.append(pool(target-point)/SCALE)
    return torch.cat(inputs,dim=2),torch.cat(values,dim=2)


def query_features(x, center, history, native, rate):
    shared = local_features(x,center,history)
    native_gap = (pool(native-history)/SCALE).asinh()
    clock = rate.to(x).view(len(x),1,1,1,1).expand_as(shared[:,:1])
    lead = torch.arange(1,21,device=x.device,dtype=x.dtype).view(1,1,20,1,1).expand_as(clock)/20
    return shared,torch.cat((shared,native_gap,clock,lead),dim=1)


class LocalContextOperator(nn.Module):
    def __init__(self, conditional_difference=False):
        super().__init__()
        self.conditional_difference = conditional_difference
        self.encoder = nn.Sequential(nn.Conv3d(8,12,(1,3,3),padding=(0,1,1)),nn.SiLU(),nn.Conv3d(12,6,1))
        self.precision = nn.Conv2d(6,1,1)
        self.direct = nn.Conv3d(12,16,3,padding=1)
        self.decode = nn.Conv3d(18,16,3,padding=1)
        self.output = nn.Conv3d(16,2,1,bias=not conditional_difference)
        nn.init.zeros_(self.output.weight)
        if self.output.bias is not None:
            nn.init.zeros_(self.output.bias)

    def forward(self, examples, errors, query, direct, arm):
        key = self.encoder(examples).tanh()
        if arm=="solve_mismatch":
            errors = errors.roll(4,dims=2)
        elif arm=="solve_blank":
            errors = torch.zeros_like(errors)
        x = key.permute(0,3,4,2,1)
        y = errors.permute(0,3,4,2,1)
        xt = x.transpose(-2,-1)
        ridge = (F.softplus(self.precision(key.mean(dim=2)))+.10).permute(0,2,3,1).unsqueeze(-1)
        moment = xt@y / x.shape[-2]
        if arm=="moment_aligned":
            state = moment / ridge
        else:
            covariance = xt@x / x.shape[-2]
            eye = torch.eye(x.shape[-1],device=x.device,dtype=x.dtype)
            state = torch.linalg.solve(covariance+ridge*eye,moment)
        u = self.encoder(query).tanh().permute(0,3,4,2,1)
        retrieved = (u @ state).permute(0,4,3,1,2)
        z = F.silu(self.direct(direct))
        active = F.silu(self.decode(torch.cat((z,retrieved),dim=1)))
        if self.conditional_difference:
            neutral = F.silu(self.decode(torch.cat((z,torch.zeros_like(retrieved)),dim=1)))
            active = active-neutral
        decoded = self.output(active)
        return F.interpolate(decoded,size=(20,32,64),mode="trilinear",align_corners=True)*SCALE,state
