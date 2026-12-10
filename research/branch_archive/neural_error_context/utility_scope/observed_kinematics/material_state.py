"""Learn an unrestricted velocity correction with a transported latent memory."""
import torch
from torch import nn
from torch.nn import functional as F

ARMS = ("material", "eulerian", "reverse_material", "material_direct", "material_history")
LAYOUT = (16, 32)
LATENT = 12


def lifted(x, mode="bilinear"):
    return F.interpolate(x, size=LAYOUT, mode=mode, align_corners=False)


def backtrace(velocity, reverse=False):
    """Grid locations at the previous frame; velocity is in input pixels per snapshot."""
    n = len(velocity)
    coords = lifted(velocity.movedim(-1, 1)).movedim(1, -1)
    ny, nx = LAYOUT
    yy, xx = torch.meshgrid((torch.arange(ny, device=velocity.device, dtype=velocity.dtype)+.5) * (2/ny)-1,
                            (torch.arange(nx, device=velocity.device, dtype=velocity.dtype)+.5) * (2/nx)-1,
                            indexing="ij")
    base = torch.stack((xx, yy), -1)[None].expand(n, -1, -1, -1)
    sign = -1 if reverse else 1
    shift = coords * velocity.new_tensor((2/64, 2/32))
    return base - sign * shift


def model_inputs(data, ids, arm):
    axis = int(arm == "material_history")
    frame = [data[k][ids, axis].float() for k in ("mag", "odd", "u")]
    scale = data["unit"][ids].float()
    support = data["support_cross"][ids].float()
    dynamics = data["kinematics"][ids].float()
    return (*frame, scale, support, dynamics)


class MaterialState(nn.Module):
    def __init__(self, width, arm):
        super().__init__()
        if arm not in ARMS:
            raise ValueError(arm)
        self.arm = arm
        self.features = nn.Sequential(
            nn.Conv3d(width + 24 + 14, 28, 1), nn.SiLU(),
            nn.Conv3d(28, 28, (3, 1, 1), groups=28), nn.SiLU(),
            nn.Conv3d(28, 28, (1, 3, 3), padding=(0, 1, 1)), nn.SiLU())
        self.proposal = nn.Conv3d(28, LATENT, 1)
        self.admission = nn.Conv3d(28, LATENT, 1)
        self.initial = nn.Conv2d(28, LATENT, 1)
        self.decode = nn.Sequential(nn.Conv3d(28 + LATENT, 32, 1), nn.SiLU(),
                                    nn.Conv3d(32, 128, 1))
        nn.init.zeros_(self.decode[-1].weight)
        nn.init.zeros_(self.decode[-1].bias)

    def forward(self, base, odd, direction, scale, support, dynamics, sign=None, details=False, mode=None):
        n, leads, height, width = scale.shape
        add = torch.cat((support.asinh(), dynamics), -1)[:, None].expand(-1, leads, -1, -1, -1)
        values = torch.cat((base, odd, direction.asinh(), add), -1).movedim(-1, 1).contiguous()
        immediate = self.features[:2](values)
        hidden = self.features[2:](F.pad(immediate, (0, 0, 0, 0, 2, 0)))
        proposed = self.proposal(hidden).tanh()
        admitted = self.admission(hidden).sigmoid()
        initial = self.initial(hidden[:, :, 0]).tanh()
        convert = lambda x: lifted(x.transpose(1, 2).reshape(n*leads, LATENT, height, width)).reshape(
            n, leads, LATENT, *LAYOUT).unbind(1)
        initial_state = lifted(initial)
        state = initial_state
        flow = torch.sinh(dynamics[..., :2])
        treatment = mode or self.arm
        uses_transport = treatment in ("material", "material_history", "reverse_material")
        grid = backtrace(flow, reverse=treatment == "reverse_material") if uses_transport else None
        memory = []
        for q, g in zip(convert(proposed), convert(admitted)):
            carry = initial_state if treatment == "material_direct" else state
            if grid is not None:
                carry = F.grid_sample(carry, grid, padding_mode="border", align_corners=False)
            state = torch.lerp(carry, q, g)
            memory.append(F.avg_pool2d(state, (LAYOUT[0]//height, LAYOUT[1]//width)))
        memory = torch.stack(memory, 2)
        delta = self.decode(torch.cat((hidden, memory), 1)).movedim(1, -1)
        norm = (delta.square().mean(-1, keepdim=True) + 1e-10).sqrt()
        delta = delta * (2 * (norm/2).tanh() / norm) * scale[..., None]
        return (delta, memory) if details else delta
