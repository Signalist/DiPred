"""Matched residual heads and label-only contrastive objectives."""
from dataclasses import dataclass, replace

import torch
from torch import nn
from torch.nn import functional as F

SCALE = .02
WIDTH = 12


@dataclass(frozen=True)
class Arm:
    method: str
    features: str = "XP"
    weight: float = .05
    variant: str = "default"
    intra: bool = False
    inter: bool = False
    random: bool = False


def encoder(channels):
    return nn.Sequential(nn.Conv2d(channels, WIDTH, 3, padding=1), nn.SiLU(),
                         nn.Conv2d(WIDTH, WIDTH, 3, padding=1), nn.SiLU())


class CLHead(nn.Module):
    def __init__(self, features, stage_grouped=True):
        super().__init__()
        self.features = features
        self.stage_grouped = stage_grouped
        self.condition = encoder(6 + (0 if features in ("X", "XP") else 8))
        self.memory = nn.Linear(WIDTH, WIDTH)
        self.output = nn.Conv2d(WIDTH, 2, 3, padding=1)
        self.teacher = encoder(2)

    def forward(self, x, p, s, tape, state):
        batch = len(x)
        anchor = x[:, :, -1:]
        h = (x - anchor) / SCALE
        if self.features == "X":
            future = (x - x.mean(dim=2, keepdim=True)) / SCALE
            difference = h.diff(dim=2, prepend=h[:, :, :1])
        else:
            future, difference = (p - anchor) / SCALE, (s - p) / SCALE
        cols = [h, future, difference]
        if self.features == "XPFcontrol":
            # Equidimensional, condition-derived channels for the isolated effect of frozen features.
            cols.extend((h,future,difference,h.diff(dim=2,prepend=h[:,:,:1])))
        elif self.features.startswith("XPF"):
            stages = tape if self.features == "XPF" else tape[:, :, int(self.features[-1]):int(self.features[-1]) + 1].expand_as(tape)
            n = stages.flatten(1, 2)
            n = F.interpolate(n.flatten(1, 2), size=x.shape[-2:], mode="nearest").unflatten(1, (8, 20))
            # Flattening the tape keeps all four stages of u before those of v.
            reference = anchor.repeat_interleave(4, dim=1) if self.stage_grouped else anchor.repeat(1, 4, 1, 1, 1)
            cols.append((n - reference) / SCALE)
        inp = torch.cat(cols, dim=1).transpose(1, 2).flatten(0, 1)
        feature = self.condition(inp)
        if state is not None:
            state = state[:, None].expand(-1, 20, -1) if state.ndim == 2 else state
            memory = self.memory(state).flatten(0, 1)[:, :, None, None]
            feature = feature + memory
        pooled = F.adaptive_avg_pool2d(feature, (2, 4)).view(batch, 20, WIDTH, 8)
        delta = self.output(feature).unflatten(0, (batch, 20)).transpose(1, 2)
        return s + SCALE * delta, pooled.flatten(-2), pooled.mean((1, 3))

    def residual_embedding(self, label):
        b, _, t, _, _ = label.shape
        r = label.transpose(1, 2).flatten(0, 1) / SCALE
        return F.adaptive_avg_pool2d(self.teacher(r), (2, 4)).view(b, t, -1)

    def inference_count(self):
        return sum(p.numel() for name, p in self.named_parameters() if not name.startswith("teacher."))


def frames(x):
    return x.transpose(1, 2).flatten(2)


def gram(z, v=None):
    v = z if v is None else v
    return F.normalize(z, dim=-1) @ F.normalize(v, dim=-1).mT


def prediction_loss(q, y):
    e = (q - y) / SCALE
    mean = e.mean(dim=2, keepdim=True)
    return (e - mean).square().mean() + .5 * mean.square().mean()


def pair_loss(z, teacher, arm):
    u = F.normalize(z.flatten(0, 1), dim=-1)
    v = F.normalize(teacher.flatten(0, 1), dim=-1)
    if arm.variant == "align":
        return (1 - (u * v.detach()).sum(dim=-1)).mean() + (1 - (u.detach() * v).sum(dim=-1)).mean()
    sim = u @ v.T
    label = torch.arange(len(u), device=z.device)
    if arm.variant == "continuous":
        return F.mse_loss(sim, gram(v.detach()))
    if arm.variant == "same-lead":
        # Restrict the distractors to the same lead, so lead alone cannot solve retrieval.
        same = label[:,None] % 20 == label[None,:] % 20
        logits = (sim / .15).masked_fill(~same, torch.finfo(sim.dtype).min)
        return .5 * (F.cross_entropy(logits,label) + F.cross_entropy(logits.T,label))
    if arm.variant == "supcon":
        # Same lead and nearest residual morphology are positive across distinct sampled episodes.
        physical = gram(v.detach())
        allowed = (label[:, None] % 20 == label[None, :] % 20) & (label[:, None] != label[None, :])
        nearest = physical.masked_fill(~allowed, -2).argmax(dim=1)
        log_prob = (sim / .15).log_softmax(dim=1)
        return -.5 * (log_prob[label, label] + log_prob[label, nearest]).mean()
    return .5 * (F.cross_entropy(sim / .15, label) + F.cross_entropy(sim.T / .15, label))


def overlap(z, dy, dx, shifted):
    """Rectangular overlap with no padding or periodic wrap."""
    h,w=z.shape[-2:]
    if shifted:
        return z[...,max(dy,0):min(h,h+dy),max(dx,0):min(w,w+dx)]
    return z[...,max(-dy,0):min(h,h-dy),max(-dx,0):min(w,w-dx)]


def space_time_gram(left, right, dy, dx):
    a = overlap(left,dy,dx,False).flatten(-3)
    b = overlap(right,dy,dx,True).flatten(-3)
    return gram(a,b)


def spacetime_loss(codes, residuals, variant):
    z = torch.cat(codes,1).unflatten(-1,(WIDTH,2,4))
    e = torch.cat([F.adaptive_avg_pool2d(frames.transpose(1,2).flatten(0,1),(2,4)).unflatten(0,(len(frames),20))
                   for frames in residuals],1)
    diag = torch.eye(z.shape[1],dtype=torch.bool,device=z.device)
    shifts = [(dy,dx) for dy in (-1,0,1) for dx in (-1,0,1)]
    if variant=="temporal":
        shifts=[(0,0)]
    elif variant=="spatial":
        shifts.remove((0,0))
    terms=[]
    for dy,dx in shifts:
        error=(space_time_gram(z,z,dy,dx)-space_time_gram(e,e,dy,dx)).square()
        if variant=="temporal":
            error=error[:,~diag]
        elif variant=="spatial":
            error=error[:,diag]
        elif (dy,dx)==(0,0):
            error=error[:,~diag]
        terms.append(error.mean())
    return torch.stack(terms).mean()


def auxiliary(net, z, residuals, arm):
    if arm.method == "spacetime":
        dynamic = [e-e.mean(2,keepdim=True) for e in residuals]
        return spacetime_loss(z,dynamic,arm.variant)
    if arm.method == "combined":
        left, right = (decode_arm(text, arm.features) for text in arm.variant.split("+"))
        if arm.random:
            left, right = replace(left, random=True), replace(right, random=True)
        return (left.weight * auxiliary(net, z, residuals, left)
                + right.weight * auxiliary(net, z, residuals, right)) / arm.weight
    if arm.random:
        # Same budget and objective; use a nonidentity time permutation and cross-episode roll.
        order = (torch.arange(20, device=z[0].device) * 7 + 3) % 20
        residuals = [e.roll(1, dims=0).index_select(2, order) for e in residuals]
    terms = []
    if arm.method in ("conditional", "diffusion"):
        return torch.stack([pair_loss(v, net.residual_embedding(e), arm) for v, e in zip(z, residuals)]).mean()
    if arm.method == "regime":
        # Each target is built from sample dynamics, without a Re/trajectory identity label.
        shapes, flow, amplitude = [], [], []
        for e in residuals:
            e = e - e.mean(dim=2, keepdim=True)
            energy = e.square().mean((2,3,4),keepdim=True).clamp_min(1e-12).sqrt()
            amplitude.append(energy.flatten(1))
            e = e / energy
            curl = e[:,1,:,1:,1:] - e[:,1,:,1:,:-1] - e[:,0,:,1:,1:] + e[:,0,:,:-1,1:]
            coef = torch.fft.rfft2(curl,norm="ortho")
            spectrum = coef.abs()
            shapes.append(frames(e).flatten(1) if arm.variant=="shape" else
                          (e.square().mean(2).sqrt().flatten(1) if arm.variant=="split" else frames(e).mean(1)))
            if arm.variant=="phase-flow":
                prev,next_=coef[:,:-1],coef[:,1:]
                phase=(next_*prev.conj())/(next_.abs()*prev.abs()).clamp_min(1e-8)
                local=F.adaptive_avg_pool2d(e.transpose(1,2).flatten(0,1),(4,8)).view(len(e),20,-1)
                magnitude=(spectrum.square().mean(1)+1e-8).log()
                flow.append(torch.cat((local.square().mean(1).sqrt(),magnitude.flatten(1),
                    phase.real.mean(1).flatten(1),phase.imag.mean(1).flatten(1)),dim=-1))
            elif arm.variant=="flow":
                flow.append(torch.cat((curl.flatten(2).mean(1),spectrum.flatten(2).mean(1),
                                       curl.diff(dim=1).abs().flatten(2).mean(1)),dim=-1))
            else:
                flow.append(torch.cat((curl.flatten(2),spectrum.flatten(2)),dim=-1).mean(1))
        code = torch.cat([v.mean(1) for v in z])
        target = torch.cat([torch.cat((a,b),1) for a,b in zip(shapes,flow)])
        if arm.variant=="shape":
            return F.mse_loss(gram(code),gram(torch.cat(shapes)))
        if arm.variant=="split":
            invariant,specific=code.chunk(2,dim=-1)
            amp=torch.cat(amplitude).clamp_min(1e-8).log()
            d=torch.cdist(amp,amp).square()
            target_amp=(-d).exp()
            separated=(F.normalize(invariant,dim=0).T @ F.normalize(specific,dim=0)).square().mean()
            return F.mse_loss(gram(invariant),gram(target))+.3*F.mse_loss(gram(specific),target_amp)+.02*separated
        if arm.variant=="default":
            # Keeping the exact original feature concatenation preserves default fitted arms.
            return F.mse_loss(gram(code),gram(target))
        return F.mse_loss(gram(code),gram(torch.cat(flow)))
    labels = [frames(e - e.mean(dim=2, keepdim=True) if arm.variant in ("dynamic", "increment") else e)
              for e in residuals]
    if arm.variant == "increment":
        labels = [e.diff(dim=1, prepend=e[:, :1]) for e in labels]
    if arm.variant == "full":
        return F.mse_loss(gram(torch.cat(z, dim=1)), gram(torch.cat(labels, dim=1)))
    if arm.method == "gram" or arm.intra:
        for v, e in zip(z, labels):
            diff = gram(v) - gram(e)
            if arm.variant == "off-diagonal":
                mask = ~torch.eye(20, dtype=torch.bool, device=v.device)
                terms.append(diff[:, mask].square().mean())
            elif arm.variant == "distance":
                i = torch.arange(20, device=v.device)
                terms.append((diff.square() * ((i[:, None] - i).abs() + 1) / 20).mean())
            elif arm.variant == "direction-amplitude":
                target_norm = e.square().mean(-1).sqrt()
                code_norm = v.square().mean(-1).sqrt()
                normalize = lambda n: n / n.mean(-1, keepdim=True).clamp_min(1e-8)
                terms.append(diff.square().mean() + .1 * F.mse_loss(normalize(code_norm), normalize(target_norm)))
            else:
                terms.append(diff.square().mean())
    if arm.inter:
        for j in range(len(z) - 1):
            terms.append(F.mse_loss(gram(z[j], z[j + 1]), gram(labels[j], labels[j + 1])))
            if arm.variant == "multiscale":
                terms.append(F.mse_loss(gram(z[j].mean(1, keepdim=True), z[j + 1].mean(1, keepdim=True)),
                                        gram(labels[j].mean(1, keepdim=True), labels[j + 1].mean(1, keepdim=True))))
    if arm.variant=="trajectory-scale":
        # Cross-episode geometry of pooled dynamics complements the intra/inter frame terms.
        episode_code=torch.cat(z,dim=1).std(dim=1,unbiased=False)
        episode_residual=torch.cat(labels,dim=1).std(dim=1,unbiased=False)
        terms.append(F.mse_loss(gram(episode_code),gram(episode_residual)))
    if arm.variant=="state-propagation":
        carry=torch.stack([v.unflatten(-1,(WIDTH,8)).mean((1,3)) for v in z],dim=1)
        target=torch.stack([e.mean(1) for e in labels],dim=1)
        terms.extend((F.mse_loss(gram(carry),gram(target)),
                      F.mse_loss(gram(carry.diff(dim=1)),gram(target.diff(dim=1)))))
    if not terms:
        raise ValueError(arm)
    return torch.stack(terms).mean()


def encode_arm(arm):
    return "~".join((arm.method, arm.variant, str(arm.weight), str(int(arm.intra)), str(int(arm.inter))))


def decode_arm(value, features):
    kind, variant, weight, intra, inter = value.split("~")
    return Arm(kind, features, float(weight), variant, bool(int(intra)), bool(int(inter)))
