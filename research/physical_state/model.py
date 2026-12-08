"""Frozen local velocity transitions and matched supervised readouts in physical velocity units."""
import torch

ARMS = ('residual', 'conditioned', 'physical', 'direct', 'scrambled')
UNIT = .025
PERM = (0, 13, 6, 18, 2, 11, 4, 15, 8, 1, 17, 5, 12, 3, 19, 9, 14, 7, 16, 10)


class Moments:
    """Double precision sufficient statistics. Scale-invariant ridge on standardized columns."""
    def __init__(self):
        self.xx = self.xy = None

    def add(self, x, y):
        x = x.double()
        y = y.double()
        xx, xy = x.mT @ x, x.mT @ y
        if self.xx is None:
            self.xx, self.xy = xx, xy
        else:
            self.xx += xx
            self.xy += xy

    def solve(self, ridge=.005):
        scale = self.xx.diag().clamp_min(1e-10)
        return torch.linalg.solve(self.xx + ridge * scale.diag(), self.xy).float()


def library(s):
    """Local two-component stencil with replicated edge values; no assumed periodic padding."""
    left = torch.cat([s[..., :1], s[..., :-1]], -1)
    right = torch.cat([s[..., 1:], s[..., -1:]], -1)
    up = torch.cat([s[..., :1, :], s[..., :-1, :]], -2)
    down = torch.cat([s[..., 1:, :], s[..., -1:, :]], -2)
    dx, dy = (right-left)/2, (down-up)/2
    return torch.cat([s, dx, dy, right+left-2*s, down+up-2*s,
                      s[:,:1]*dx, s[:,1:]*dy, s[:,:1]*dy, s[:,1:]*dx], 1)


def evolve(s, weights):
    return s + (library(s).movedim(1,-1) @ weights).movedim(-1,1)


def shifted(block, boundary):
    return torch.cat([boundary[:,:,-1:], block[:,:,:-1]], 2)


def design(arm, h, r, b, p, ops):
    """Each column is available before issue. r=0 on cold start, otherwise previous X-B or P-B."""
    t = torch.arange(1,21,device=b.device).view(1,1,20,1,1)
    decay = torch.exp(-t/5)
    last, avg = r[:,:,-1:], r.mean(2,keepdim=True)
    drift = r[:,:,-1:] - r[:,:,-4:-3]
    # A common provisional path for comparing the two representations.
    prior = avg + (last-avg)*decay
    q = p + prior
    old_b = shifted(b,h-r)
    old_q = shifted(q,h)
    old_r = old_q-old_b
    if arm == 'residual':
        # Includes no current B/H/P in any correction feature.
        rpred = evolve(shifted(prior,r), ops['residual'])
        columns = [last, avg, drift, r[:,:,:5].mean(2,keepdim=True), prior, r, rpred-prior, rpred-last]
    else:
        columns = [last, avg, h[:,:,-1:]-p, h.mean(2,keepdim=True)-p,
                   p-b, b-b.mean(2,keepdim=True)]
        if arm in ('physical','scrambled'):
            F = ops[arm]
            native_next = evolve(old_b,F)
            # Independent variable defect and state-dependent response; sum = F(old_q)-b.
            a, d = evolve(old_q,F)-native_next, native_next-b
        elif arm == 'conditioned':
            a = evolve(old_r,ops['residual'])
            d = old_b-b
        elif arm == 'direct':
            a, d = old_r, shifted(p,h)-p
        else:
            raise ValueError(arm)
        columns += [a,d]
    # Saturating direction features keep out-of-support native defects from cancelling B identically.
    return torch.stack([torch.tanh(v.expand_as(b)/UNIT) for v in columns],-1)


def correct(arm, h, r, b, p, ops, weights):
    z = design(arm,h,r,b,p,ops)
    n,c,t,y,x,k = z.shape
    z = z.reshape(n,c,4,5,y,x,k)
    change = (z*weights[None,:,:,None,None,None,:]).sum(-1).reshape_as(b)
    return p + change

