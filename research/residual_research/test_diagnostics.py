"""Regression checks for diagnostic geometry and matched scoring."""
import numpy as np

from .aggregate import paired
from .structure import continuity, localization, matrices, spectrum


def test_matrixization_preserves_physical_energy():
    field = np.arange(2*3*2*4*6, dtype=float).reshape(2, 3, 2, 4, 6)
    packed = matrices(field)
    np.testing.assert_array_equal(packed['uv'][..., :6], packed['u'])
    np.testing.assert_array_equal(packed['uv'][..., 6:], packed['v'])
    np.testing.assert_allclose((packed['uv']**2).sum((-2, -1)), (field**2).sum((-3, -2, -1)))


def test_energy_and_effective_rank():
    result = spectrum(np.r_[4., 3., np.zeros(18)][None])
    np.testing.assert_allclose(result['e1'], .64)
    np.testing.assert_allclose(result['relerr1'], .6)
    np.testing.assert_allclose(result['rank99'], 2)
    np.testing.assert_allclose(result['effective_rank'], np.exp(-.64*np.log(.64)-.36*np.log(.36)))


def test_subspace_invariant_to_sign_and_order():
    basis = np.eye(10)[None]
    swapped = basis.copy()
    swapped[..., 1:3] = -basis[..., [2, 1]]
    _, result = continuity(basis, swapped)
    np.testing.assert_allclose(result['d3'], 0)
    np.testing.assert_allclose(result['assignment3'], 1)
    np.testing.assert_allclose(result['diag3'], 1/3)
    np.testing.assert_allclose(result['reorder3'], 1)


def test_periodogram_partitions_residual_energy():
    grid = np.random.default_rng(4).normal(size=(2, 3, 2, 32, 64))
    result = localization(grid, grid)
    total = sum(result[f'{band}_frequency'] for band in ('low','mid','high'))
    np.testing.assert_allclose(total, 1.)


def test_paired_bootstrap_maintains_trajectory_match():
    native = np.array([1., 2., 6., 13.])
    gain, lo, hi = paired(native, native*.75)
    np.testing.assert_allclose([gain, lo, hi], 25.)
