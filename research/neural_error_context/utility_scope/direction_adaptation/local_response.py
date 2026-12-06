"""Instance-wise local response estimation, followed by a free signed field decoder."""
import torch
from torch import nn
from torch.nn import functional as F

ARMS = ("adapt_matrix", "adapt_scalar", "adapt_amortized", "adapt_displaced", "adapt_history")
DIRECTED = ("directed_matrix", "directed_scalar")
QUERY_WIDTH = 4
RIDGE = .08
RESPONSE_CAP = 2.5


def response_matrix(gram, cross, mode="matrix"):
    if mode == "amortized":
        return cross
    if mode == "scalar":
        xx = gram.diagonal(dim1=-2, dim2=-1).sum(-1) + 2 * RIDGE
        yx = cross.diagonal(dim1=-2, dim2=-1).sum(-1)
        eye = torch.eye(2, dtype=xx.dtype, device=xx.device)
        return (yx / xx)[..., None, None] * eye
    aa = gram[..., 0, 0] + RIDGE
    bb = .5 * (gram[..., 0, 1] + gram[..., 1, 0])
    dd = gram[..., 1, 1] + RIDGE
    det = (aa * dd - bb.square()).clamp_min(RIDGE * RIDGE * .9)
    adj = torch.stack((dd, -bb, -bb, aa), -1).unflatten(-1, (2, 2))
    return cross @ adj / det[..., None, None]


def bound_response(matrix):
    norm = (matrix.square().sum((-2, -1), keepdim=True) + 1e-12).sqrt()
    return matrix * (RESPONSE_CAP * (norm / RESPONSE_CAP).tanh() / norm)


def direction_map(matrix, direction):
    tile = direction.unflatten(-1, (2, 64))
    return (matrix @ tile).flatten(-2)


def bound_velocity(v):
    norm = (v.square().mean(-1, keepdim=True) + 1e-10).sqrt()
    return v * (2 * (norm / 2).tanh() / norm)


def uniform_estimate(gram, cross, query):
    response = response_matrix(gram.mean(1, keepdim=True), cross.mean(1, keepdim=True))
    return bound_velocity(direction_map(bound_response(response), query))


class DirectionAdapter(nn.Module):
    def __init__(self, inputs, arm):
        super().__init__()
        if arm not in ARMS + DIRECTED:
            raise ValueError(arm)
        self.arm = arm
        self.features = nn.Sequential(
            nn.Conv3d(inputs, 28, 1), nn.SiLU(),
            nn.Conv3d(28, 28, (3, 1, 1), groups=28), nn.SiLU(),
            nn.Conv3d(28, 28, (1, 3, 3), padding=(0, 1, 1)), nn.SiLU(),
            nn.Conv3d(28, 28, 1), nn.SiLU(),
        )
        self.support = nn.Sequential(nn.Linear(9, 20), nn.SiLU(), nn.Linear(20, QUERY_WIDTH))
        self.ask = nn.Conv3d(28, QUERY_WIDTH, 1)
        self.decode = nn.Sequential(
            nn.Conv3d(28 + 128 + 12, 36, 1), nn.SiLU(),
            nn.Conv3d(36, 36, (1, 3, 3), padding=(0, 1, 1), groups=4), nn.SiLU(),
            nn.Conv3d(36, 128, 1),
        )
        nn.init.zeros_(self.decode[-1].weight)
        nn.init.zeros_(self.decode[-1].bias)

    def local_moments(self, hidden, key, gram, cross, fixed=False):
        if fixed:
            return (g.mean(1, keepdim=True).expand(-1, hidden.shape[2], -1, -1, -1, -1)
                    for g in (gram, cross))
        weights = F.softplus(self.support(key)) + .02
        weights = weights / weights.sum(1, keepdim=True)
        query = self.ask(hidden).movedim(1, -1).softmax(-1)
        base = torch.einsum("bsyxk,btyxk->btsyx", weights, query)
        return (torch.einsum("btsyx,bsyxij->btyxij", base, g) for g in (gram, cross))

    def forward(self, base, odd, direction, scale, key, gram, cross, sign=None, details=False,
                state_mode="learned", return_state=False):
        if sign is not None:
            raise ValueError("Response alignment is specified by the measured support moments")
        x = torch.cat((base, odd, direction.asinh()), -1).movedim(-1, 1).contiguous()
        prefix = self.features[:2](x)
        hidden = self.features[2:](F.pad(prefix, (0, 0, 0, 0, 2, 0)))
        gram, cross = self.local_moments(hidden, key, gram, cross, fixed=state_mode == "uniform")
        if state_mode == "zero_signed":
            cross = torch.zeros_like(cross)
        mode = self.arm.split("_")[-1]
        response = bound_response(response_matrix(gram, cross, mode))
        turning = direction_map(response, direction)
        geometry = torch.cat([u.flatten(-2).asinh() for u in (gram, cross, response)], -1)
        features = torch.cat((hidden.movedim(1, -1), turning.asinh(), geometry), -1).movedim(-1, 1).contiguous()
        raw = self.decode(features).movedim(1, -1)
        if self.arm in DIRECTED:
            raw = turning * (2 * (raw.mean(-1, keepdim=True) / 2).tanh())
        field = bound_velocity(raw) * scale[..., None]
        if return_state:
            return field, response, turning
        return (field, hidden) if details else field


def adapt_inputs(data, idx, arm):
    j = int(arm == "adapt_history")
    query = [data[name][idx, j].float() for name in ("mag", "odd", "u")]
    response = "displaced" if arm == "adapt_displaced" else "cross"
    support = [data[name][idx].float() for name in ("key", "gram", response)]
    return (*query, data["unit"][idx].float(), *support)
