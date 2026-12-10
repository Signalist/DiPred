"""Analytic retrospective amplitude bounds at distinct partition granularities."""
import torch

from .probes import regions

PARTITIONS = ('global', 'trajectory', 'window', 'lead', 'variable', 'region', 'frequency', 'position')


def optimum(a, q):
    scale = torch.where(q > 0, a/q.clamp_min(1e-40), 0)
    bounded = scale.clamp(0, 1)
    gain = torch.stack((2*bounded*a-bounded.square()*q, a*scale), dim=0)
    return gain if a.ndim == 0 else gain.flatten(1).sum(1)


def moments(a, q, a_freq, q_freq):
    # Every element retains the original field-wide denominator until the final report.
    field = torch.stack((a, q))
    region = regions(a.shape, a.device)
    return {
        'global': field.sum((1,2,3,4,5), dtype=torch.float64),
        'trajectory': field.sum((1,2,3,4,5), dtype=torch.float64),
        'window': field.sum((2,3,4,5), dtype=torch.float64),
        'lead': field.sum((1,2,4,5), dtype=torch.float64),
        'variable': field.sum((1,3,4,5), dtype=torch.float64),
        'region': torch.stack([field[..., region == i].sum((1,2,3,4), dtype=torch.float64)
                               for i in range(16)], dim=1),
        'frequency': torch.stack((a_freq, q_freq)).sum((1,2,3), dtype=torch.float64),
        'position': field.sum((1,2,3), dtype=torch.float64),
    }


def summarize(accumulated, denominator):
    output = {}
    for group in PARTITIONS:
        rows = [row[group] for row in accumulated]
        if group == 'trajectory':
            values = torch.stack([optimum(*row) for row in rows]).sum(0)
        elif group == 'window':
            values = torch.stack(rows).sum(0)
        else:
            values = optimum(*torch.stack(rows).sum(0))
        output[group] = (values/denominator).tolist()
    return output
