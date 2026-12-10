"""Post-hoc phase projection on real trajectories, separate from deployment."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from .physics import basis, derivatives

TERMS = {'spatial': (0, 1), 'temporal': (2,), 'amplitude': (3,),
         'space_time': (0, 1, 2), 'joint': (0, 1, 2, 3)}


def block_matrix(fields, size):
    n, k, channels, steps, ny, nx = fields.shape
    if size == 0:
        return fields.permute(0, 3, 2, 4, 5, 1).reshape(n, steps, 1, 1, channels*ny*nx, k)
    return (fields.reshape(n, k, channels, steps, ny//size, size, nx//size, size)
            .permute(0, 3, 4, 6, 2, 5, 7, 1).reshape(n, steps, ny//size, nx//size, -1, k))


def project(matrix, r, indices):
    x = matrix[..., indices].double()
    y = r.double()
    gram = x.transpose(-2, -1) @ x
    penalty = gram.diagonal(dim1=-2, dim2=-1).mean(-1)
    diagonal = (penalty * 1e-6 + 1e-14)[..., None, None]
    w = torch.linalg.solve(gram + diagonal*torch.eye(len(indices), device=x.device, dtype=x.dtype),
                           x.transpose(-2, -1) @ y)
    return (x@w).float(), w.squeeze(-1).float()


def restore(fitted, size, shape):
    n, channels, steps, ny, nx = shape
    if not size:
        return fitted.reshape(n, steps, channels, ny, nx).transpose(1,2)
    return (fitted.reshape(n, steps, ny//size, nx//size, channels, size, size)
            .permute(0, 4, 1, 2, 5, 3, 6).reshape(shape))


def diagnose(history, base, residual, spacing, cases):
    rows = []
    modes = basis(history, base, spacing)
    for width in (0, 8):
        matrix = block_matrix(modes, width)
        truth = block_matrix(residual.unsqueeze(1), width)
        for name, indices in TERMS.items():
            fitted, coeffs = project(matrix, truth, indices)
            terms = tuple(x.mean((2,3,4,5)).cpu().numpy()
                          for x in (truth.square(), (truth-fitted).square(), fitted.square(), 2*truth*fitted))
            for i, case in enumerate(cases):
                for lead in range(base.size(2)):
                    rows.append(dict(file=case['file'], start=case['start'], lead=lead+1,
                                     basis=name, block_size=width, r2=terms[0][i,lead],
                                     mse=terms[1][i,lead], Q=terms[2][i,lead], two_A=terms[3][i,lead],
                                     median_abs_coefficient=float(coeffs[i,lead].abs().median())))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('cache', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    sample = torch.load(args.cache/'selection.pt', map_location='cpu')
    h, b, r = sample['history'], sample['base'], sample['truth']-sample['base']
    spacing = (.003421664, -.003421664, .02)
    rows = diagnose(h, b, r, spacing, sample['cases'])
    pd.DataFrame(rows).to_csv(args.output/'phase_oracle_selection.csv', index=False)
    matrix = block_matrix(basis(h[:1], b[:1], spacing), 8)
    truth = block_matrix(r[:1].unsqueeze(1), 8)
    fitted, weights = project(matrix, truth, TERMS['joint'])
    prediction = restore(fitted, 8, r[:1].shape)
    bx, by = derivatives(b[:1], spacing)
    xx, yy = derivatives(sample['truth'][:1], spacing)
    lead = 9
    np.savez(args.output/'phase_case.npz', origin=sample['cases'][0]['start'], case=sample['cases'][0]['file'],
             lead=lead+1, b=b[0,:,lead].numpy(), r=r[0,:,lead].numpy(),
             oracle=prediction[0,:,lead].numpy(), coeff=weights[0,lead].numpy(),
             vor_b=(bx[0,1,lead]-by[0,0,lead]).numpy(),
             vor_truth=(xx[0,1,lead]-yy[0,0,lead]).numpy())


if __name__ == '__main__':
    main()
