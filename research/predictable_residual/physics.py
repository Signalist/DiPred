"""Observable kinematics on a signed, rectilinear measurement grid."""

import torch
from torch.nn import functional as F


def temporal(history, base, dt):
    # At Lead 1 the previous frame is observed. At Lead 20 use a backward difference.
    joined = torch.cat((history[:, :, -1:], base), dim=2)
    return torch.gradient(joined, spacing=(dt,), dim=(2,))[0][:, :, 1:]


def derivatives(base, spacing):
    dx, dy, _ = spacing
    by, bx = torch.gradient(base, spacing=(dy, dx), dim=(-2, -1), edge_order=2)
    return bx, by


def local_mean(value, size=5):
    flat = value.reshape(-1, 1, *value.shape[-2:])
    return F.avg_pool2d(flat, size, stride=1, padding=size // 2,
                        count_include_pad=False).reshape_as(value)


def bands(shape, spacing, device):
    ny, nx = shape
    dx, dy, _ = spacing
    ky = torch.fft.fftfreq(ny, d=abs(dy), device=device)
    kx = torch.fft.fftfreq(nx, d=abs(dx), device=device)
    radius = torch.hypot(ky[:, None], kx)
    # Cutoffs in spatial cycles/m, corresponding to 16 and 16/3 x-grid cells.
    return torch.bucketize(radius.contiguous(), radius.new_tensor([1/(16*abs(dx)), 3/(16*abs(dx))]))


def magnitude(value):
    return value.square().mean(1).sqrt()


def basis(history, base, spacing):
    dx, dy, dt = spacing
    bx, by = derivatives(base, spacing)
    bt = temporal(history, base, dt)
    history_mean = history.mean(dim=2, keepdim=True)
    # Coefficients on these terms have units of grid steps, frames, and unitless gain.
    return torch.stack((bx * abs(dx), by * abs(dy), bt * dt,
                        base - history_mean), dim=1)


def observable(history, base, spacing):
    dx, dy, dt = spacing
    bx, by = derivatives(base, spacing)
    bt = temporal(history, base, dt)
    hx, hy = derivatives(history[:, :, -1:], spacing)
    ht = (history[:, :, -1:] - history[:, :, -3:-2]) / (2 * dt)
    bxx = torch.gradient(bx, spacing=(dx,), dim=(-1,), edge_order=2)[0]
    byy = torch.gradient(by, spacing=(dy,), dim=(-2,), edge_order=2)[0]
    vol = base[:, 1].shape
    x = torch.linspace(-1, 1, vol[-1], device=base.device).expand(vol)
    y = torch.linspace(1, -1, vol[-2], device=base.device)[None, None, :, None].expand(vol)
    lead = torch.linspace(0, 1, vol[1], device=base.device)[None, :, None, None].expand(vol)
    gradient = (magnitude(bx).square() + magnitude(by).square()).sqrt()
    vorticity = bx[:, 1] - by[:, 0]
    shear = by[:, 0] + bx[:, 1]
    var = (local_mean(base.square()) - local_mean(base).square()).clamp_min(0)
    # Local band-pass responses from differences of spatial averaging kernels.
    multi = local_mean(base, 3) - local_mean(base, 9)
    history_std = history.std(2).square().mean(1).sqrt()[:, None].expand(vol)
    return torch.stack((x, y, lead, x*x, y*y, lead*lead, x*y, x*lead, y*lead,
                        base[:, 0], base[:, 1], gradient, vorticity, vorticity.abs(),
                        shear.abs(), magnitude(base-local_mean(base)), magnitude(bxx+byy),
                        magnitude(multi), var.mean(1).sqrt(), magnitude(bt), magnitude(bt-ht),
                        (magnitude(bx-hx).square()+magnitude(by-hy).square()).sqrt(),
                        magnitude(base-history[:, :, -1:]), history_std,
                        (bx[:, 0]-by[:, 1]).abs()), dim=-1)


FEATURES = (
    'x', 'y', 'lead', 'x2', 'y2', 'lead2', 'xy', 'x_lead', 'y_lead', 'u', 'v',
    'gradient', 'signed_vorticity', 'vorticity', 'shear', 'local_anomaly',
    'laplacian', 'local_bandpass', 'local_std', 'time_derivative', 'time_derivative_gap',
    'gradient_gap', 'history_gap', 'history_temporal_std', 'normal_strain',
)
