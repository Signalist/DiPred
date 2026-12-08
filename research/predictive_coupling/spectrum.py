"""Fit frequency-resolved partial reduced-rank regression on source trajectories."""
import hashlib
import math
import numpy as np
import torch
from .fit import OUT, digest, tapes, verify_split
from research.physical_state.data import common_windows

ARMS = ('spectral', 'spectral_direct', 'context', 'past_pca', 'shuffle')
NC, NR, NY, RANK = 30, 40, 40, 4
RIDGE = .01


class Features:
    def __init__(self, device):
        y = torch.fft.fftfreq(32, device=device)[:, None]
        x = torch.fft.fftfreq(64, device=device)[None, :]
        boundary = (x == 0) | (x == -.5)
        self.flip = (((x < 0) & ~boundary) | (boundary & (y < 0))).flatten()
        radius = (x.square() + y.square()).sqrt()
        self.bands = torch.bucketize(radius, torch.tensor([0., .125, .25], device=device)).flatten()
        k = torch.arange(5, device=device)[:, None]
        t = torch.arange(20, device=device)[None, :]
        self.dct = (math.sqrt(.1) * torch.cos(math.pi * k * (t + .5) / 20))
        self.dct[0] /= math.sqrt(2)

    def transform(self, x):
        f = torch.fft.fft2(x.contiguous(), norm='ortho').flatten(-2).permute(0, 3, 1, 2)
        return torch.where(self.flip[None, :, None, None], f.conj(), f).flatten(2)

    def fields(self, h, b, p, r):
        c = torch.cat([self.transform(torch.einsum('bctyx,kt->bckyx', a, self.dct)) for a in (h, b, p)], -1)
        return c, self.transform(r)

    def inverse(self, f):
        s = torch.where(self.flip[None, :, None], f.conj(), f)
        return torch.fft.ifft2(s.permute(0, 2, 1).reshape(-1, 2, 20, 32, 64), norm='ortho').real

def permute(r, rows, j):
    order = []
    for row in rows:
        key = '{}:{}:{}:order-control'.format(row['file'], row['start'], j)
        seed = int.from_bytes(hashlib.sha256(key.encode()).digest()[:4], 'little')
        order.append(np.random.RandomState(seed).permutation(20))
    ids = torch.as_tensor(np.stack(order), device=r.device)[:, None, None, :]
    s = r.reshape(len(rows), -1, 2, 20)
    return s.gather(3, ids.expand_as(s)).flatten(2)


def hermitian(a):
    return (a + a.mH) / 2


def solve(gram, arm):
    # Row-vector convention. Standardize inputs from fit only; outputs retain physical units.
    dim = NC + NR
    std = gram.diagonal().real.clamp_min(1e-18).sqrt()
    std[dim:] = 1
    cov = gram / (std[:, None] * std[None, :])
    cc = cov[:NC, :NC] + RIDGE * torch.eye(NC, device=cov.device)
    cr = torch.linalg.solve(cc, cov[:NC, NC:dim])
    cy = torch.linalg.solve(cc, cov[:NC, dim:])
    # These are covariances of the actual residuals after ridge partialling.
    proj = torch.eye(len(cov), dtype=cov.dtype, device=cov.device)[:, NC:]
    proj[:NC] = -torch.cat([cr, cy], 1)
    partial = hermitian(proj.mH @ cov @ proj)
    xx, xy = partial[:NR, :NR], partial[:NR, NR:]
    s, e = torch.linalg.eigh(xx)
    s = s.clamp_min(0) + RIDGE
    white = (e * s.rsqrt()) @ e.mH
    cross = white @ xy
    if arm == 'context':
        w = torch.zeros_like(xy)
    elif arm == 'past_pca':
        modes = e[:, -RANK:]
        w = (modes / s[-RANK:]) @ (modes.mH @ xy)
    elif arm == 'spectral_direct':
        _, v = torch.linalg.eigh(hermitian(cross.mH @ cross))
        v = v[:, -RANK:]
        w = white @ (cross @ v) @ v.mH
    else:
        u, sig, vh = torch.linalg.svd(cross, full_matrices=False)
        w = white @ (u[:, :RANK] * sig[:RANK]) @ vh[:RANK]
    return torch.cat([cy - cr @ w, w]) / std[:dim, None]


@torch.no_grad()
def fit(proto):
    f = Features('cuda')
    uv, rows, tape = tapes('fit', proto)
    grams = torch.zeros(2, 4, NC + NR + NY, NC + NR + NY, dtype=torch.complex128, device='cuda')
    for i, j, h, r, b, p, y in common_windows(uv, tape, proto):
        c, obs = f.fields(h, b, p, r)
        target = y - p
        target = f.transform(target - target.mean(2, keepdim=True))
        scrambled = permute(obs, rows[i:i+len(h)], j)
        for variant, v in enumerate((obs, scrambled)):
            data = torch.cat([c, v, target], -1)
            for band in range(4):
                x = data[:, f.bands == band].reshape(-1, data.shape[-1]).to(torch.complex128)
                grams[variant, band] += x.mH @ x
    maps = {}
    for arm in ARMS:
        maps[arm] = torch.stack([solve(g, arm) for g in grams[int(arm == 'shuffle')]]).cpu().to(torch.complex64)
    path = OUT / ('spectrum-' + proto + '.pt')
    torch.save(maps, path)
    print(proto, digest(path), 'matched coefficient max difference',
          (maps['spectral']-maps['spectral_direct']).abs().max().item(), flush=True)


class Spectrum:
    def __init__(self, proto, arm):
        self.f = Features('cuda')
        self.arm = arm
        self.w = torch.load(OUT / ('spectrum-' + proto + '.pt'))[arm].cuda()

    def issue(self, h, r, b, p, j, rows):
        c, obs = self.f.fields(h, b, p, r)
        if self.arm == 'shuffle':
            obs = permute(obs, rows, j)
        x = torch.cat([c, obs], -1)
        out = torch.empty_like(obs)
        for band in range(4):
            mask = self.f.bands == band
            out[:, mask] = x[:, mask] @ self.w[band]
        d = self.f.inverse(out)
        return p + (d - d.mean(2, keepdim=True))


if __name__ == '__main__':
    verify_split()
    for protocol in 'AB':
        fit(protocol)
