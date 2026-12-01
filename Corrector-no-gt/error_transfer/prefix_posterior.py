"""Estimate a persistent template error separately from time-correlated local fluctuations."""
import argparse

import pandas as pd
import torch

from analog import TEMPLATES, Templates
from .data import ROOT, Episodes, groups
from .local_covariance import MAX_LAG, Tiles, bankfile
from wake_audit.evaluate import configure


def pool(power, tiles):
    shape = (*power.shape[:-1], len(tiles.count))
    totals = power.new_zeros(shape)
    totals.scatter_add_(-1, tiles.group.expand_as(power), power)
    return totals / tiles.count


class Posterior:
    """Four observed five-frame blocks, a source mean and offline source lag covariances."""
    def __init__(self, mode, tiles, bank):
        self.mode = mode
        self.capture = False
        self.tiles = tiles
        self.bank = bank
        self.donor_means = None
        self.fixed_gain = None
        if self.mode.startswith('coherent_fixed'):
            self.fixed_gain = torch.load(ROOT/'weights/prefix_global_gain.pt', map_location='cuda')['gain']
        if self.mode.startswith(('span_', 'coherent')):
            self.donor_means = torch.load(TEMPLATES, map_location='cuda')['means']

    def initialize(self, x, matched, horizon):
        ids, weights, ratio, self.reference, speed = matched
        tiles = self.tiles
        blocks = x.reshape(len(x), 2, 4, 5, 32, 64).mean(3)
        data = tiles.spectrum(blocks - self.reference).transpose(2, 3)
        # Source normalization used RMS over the two components, while Templates returns vector speed.
        donor = self.bank[ids]
        if self.mode in ('transport', 'estimated_noise') or self.mode.startswith('coherent'):
            # With a common frame interval, equal traveled distance corresponds to lags scaled by velocity.
            lags = torch.arange(donor.shape[3], device=x.device) * ratio.unsqueeze(-1)
            left = lags.floor().long().clamp(max=donor.shape[3]-1)
            right = (left+1).clamp(max=donor.shape[3]-1)
            def indices(v):
                return v[:, :, None, :, None].expand_as(donor)
            donor = torch.lerp(donor.gather(3, indices(left)), donor.gather(3, indices(right)),
                               (lags-left).clamp(0, 1)[:, :, None, :, None].to(donor.dtype))
        cov = (weights[:, :, None, None, None] * donor).sum(1)
        cov = cov.permute(0, 1, 3, 2) * speed.square()[:, None, None, None] / 2
        noise = cov[..., 0].real.clamp_min(1.e-12)
        kernel = cov / noise.unsqueeze(-1)
        tap = torch.arange(4, device=x.device)
        lag = tap[:, None] - tap[None, :]
        gram = kernel[..., lag.abs()]
        gram = torch.where(lag >= 0, gram, gram.conj())
        eye = torch.eye(4, device=x.device)
        if self.mode.endswith('exchangeable'):
            # Averaging the covariance over all permutations preserves the variance of the sample mean.
            shared = (gram.real * (1 - eye)).sum((-1, -2)) / 12
            gram = eye + shared[..., None, None] * (1 - eye)
        inverse = torch.linalg.inv(gram.to(data.dtype) + .20 * eye)
        numerator = inverse.sum(-2)
        precision = numerator.sum(-1).real.clamp_min(1.e-6)
        gls = ((numerator / precision.unsqueeze(-1))[:, :, tiles.group] * data).sum(-1)
        # Estimate persistent signal power from the replicated local coefficients, accounting for
        # the expected power of a finite correlated prefix about its true temporal mean.
        if self.mode == 'estimated_noise':
            # Remove the fitted mean, leaving three complex temporal degrees of freedom.
            differences = data - gls.unsqueeze(-1)
            transformed = torch.einsum('bcfij,bcfj->bcfi', inverse[:, :, tiles.group], differences)
            query_noise = pool((differences.conj() * transformed).real.sum(-1), tiles) / 3
            noise = .25 * noise + .75 * query_noise.clamp_min(0)
        variance = noise / precision
        coherent = 0
        if self.donor_means is not None:
            # Estimate the component along disagreements of the three independently stored source means.
            # The template used for centering and all three donor fields share the observed physical scale.
            means = ratio[:, :, None, None, None] * self.donor_means[ids]
            basis = tiles.spectrum(means - self.reference.squeeze(2)[:, None])
            z = (weights.sqrt()[:, :, None, None] * basis)
            sd = variance.clamp_min(1.e-10)[:, :, tiles.group].sqrt()
            normalized = (z / sd[:, None]).flatten(2)
            obs = (gls / sd).flatten(1)
            gram = (normalized.conj() @ normalized.transpose(1, 2)).real
            rhs = (normalized.conj() @ obs.unsqueeze(-1)).real
            # Overlapping spatial windows share coefficients; avoid treating them as independent samples.
            eye3 = torch.eye(z.shape[1], device=x.device)
            factor = torch.linalg.solve(gram + 32 * eye3, rhs).squeeze(-1)
            coherent = (factor.clamp(-4, 4)[:, :, None, None] * z).sum(1)
        remainder = gls - coherent
        observed = pool(remainder.abs().square(), tiles)
        gain = (1 - variance / observed.clamp_min(1.e-12)).clamp(0, 1)
        if self.capture:
            if self.donor_means is None:
                raise ValueError('this diagnostic needs a source disagreement subspace')
            self.projected_mean = self.reference + tiles.field(coherent).unsqueeze(2)
            self.local_increment = tiles.field(gain[:, :, tiles.group] * remainder).unsqueeze(2)
        if self.mode.startswith('coherent') and self.mode != 'coherent_plain':
            # A deviation unsupported in the full channel is shrunk further before local adjustment.
            # Use the identical covariance spectra and coefficient counts in both temporal controls.
            global_signal = (observed * tiles.count).sum(-1, keepdim=True)
            global_variance = (variance * tiles.count).sum(-1, keepdim=True)
            if self.mode == 'coherent_amplitude':
                # For this control the noise scale is a single source constant per velocity channel.
                # Its only query-dependent input in normalized units is the discrepancy magnitude.
                pooled = self.bank[:, :, :4].real.mean(0)
                arithmetic = (4.8 * pooled[:, 0] + 6 * pooled[:, 1] + 4 * pooled[:, 2] + 2 * pooled[:, 3]) / 16
                total = (arithmetic.clamp_min(0) * tiles.count).sum(-1)
                global_variance = (speed.square()[:, None] / 2 * total).unsqueeze(-1)
            self.global_gain = (1 - global_variance / global_signal.clamp_min(1.e-12)).clamp(0, 1)
            if self.fixed_gain is not None:
                self.global_gain = self.fixed_gain[None, :, None].expand_as(self.global_gain)
            gain = gain * self.global_gain
        offset = coherent if self.mode == 'span_only' else coherent + gain[:, :, tiles.group] * remainder
        self.background = self.reference + tiles.field(offset).unsqueeze(2)
        innovation = torch.einsum('bcfij,bcfj->bcfi', inverse[:, :, tiles.group], data - offset.unsqueeze(-1))
        # Only five-frame physical fields are kept in memory. Interpolation uses physical lead times.
        centers = (horizon + 4) // 5 + 1
        lags = torch.arange(centers, device=x.device)[:, None] + 4 - tap
        cross = kernel[..., lags.clamp_max(MAX_LAG)] * (lags <= MAX_LAG)
        if self.mode.endswith('exchangeable'):
            cross = cross.mean(-1, keepdim=True).expand_as(cross)
        out = []
        for i in range(0, centers, 12):
            k = cross[:, :, :, i:i + 12][:, :, tiles.group]
            out.append(tiles.field(torch.einsum('bcfhi,bcfi->bchf', k, innovation)))
        self.trajectory = torch.cat(out, dim=2)
        self.gain = gain
        return self

    def transient(self, start, count):
        lead = torch.arange(start, start + count, device=self.trajectory.device)
        t = ((lead - 2) / 5).clamp_min(0)
        left = t.long()
        return torch.lerp(self.trajectory[:, :, left], self.trajectory[:, :, left + 1],
                          (t - left)[None, None, :, None, None])


def inputs():
    return Tiles(), torch.load(bankfile('ordered'), map_location='cuda')


@torch.inference_mode()
def screen(role, modes):
    data = Episodes('dipred', role)
    templates = Templates()
    tiles, bank = inputs()
    states = [Posterior(name, tiles, bank['cov']) for name in modes]
    rows = []
    gain_rows = []
    for batch in groups(data.cases(400, role), 4):
        a = data.load(batch, 400)
        x = a[:, :, :20].contiguous()
        ref = templates.context(x, [r['group'] for r in batch] if role == 'fit' else None)
        for model in states:
            model.initialize(x, ref, 400)
            if model.mode == 'coherent' and role == 'fit':
                gain_rows.append(model.global_gain.squeeze(-1).cpu())
        for t0, t1 in ((0, 20), (0, 200), (160, 200), (200, 400)):
            y = a[:, :, 20+t0:20+t1].mean(2, keepdim=True)
            prefix = x.mean(2, keepdim=True)
            pred = dict(template=ref[3], prefix=prefix, half=.5 * (ref[3] + prefix))
            for m in states:
                pred[m.mode] = m.background + m.transient(t0, t1-t0).mean(2, keepdim=True)
                pred[m.mode + '_persistent'] = m.background
            for arm, v in pred.items():
                mse = (v-y).square().mean((1, 2, 3, 4)).cpu().tolist()
                rows.extend(dict(file=r['file'], re=r['re'], start=r['start'], lo=t0+1, hi=t1, arm=arm, mse=v)
                            for r, v in zip(batch, mse))
    if gain_rows:
        gain = torch.cat(gain_rows, dim=0)
        torch.save(dict(gain=gain.mean(0), count=len(gain), origin_seed=42), ROOT/'weights/prefix_global_gain.pt')
    df = pd.DataFrame(rows)
    df.to_csv(ROOT/'results'/f"posterior_background_{role}_{'_'.join(modes)}.csv.gz", index=False)
    z = df.query('lo == 1 and hi == 200').groupby(['re', 'file', 'arm']).mse.mean().groupby(level=['re','arm']).mean()
    print(z.unstack().round(7).to_string(), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('task', choices=['screen'])
    parser.add_argument('--role', choices=['fit', 'dev'], default='dev')
    parser.add_argument('--arms', nargs='+', choices=['ordered','exchangeable','transport','estimated_noise','span_ordered','span_exchangeable','span_only','coherent','coherent_exchangeable','coherent_plain','coherent_amplitude','coherent_fixed'], default=['ordered','exchangeable'])
    args = parser.parse_args()
    configure('cuda')
    screen(args.role, args.arms)
