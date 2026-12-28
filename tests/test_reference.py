"""The convention mapping between this package and freefermions."""

import numpy as np
import pytest
from exact import configurations, free_fermion_reference, tfim_matrix


@pytest.mark.parametrize("h", [0.5, 1.0, 2.0])
def test_freefermions_matches_exact_diagonalization(h):
    L, J = 8, 1.0
    energies, states = np.linalg.eigh(tfim_matrix(L, J, h))
    probabilities = states[:, 0] ** 2
    sigma = configurations(L)
    zz = np.einsum("s,si,sj->ij", probabilities, sigma, sigma)
    n = np.arange(2**L)
    x = np.mean([states[:, 0] @ states[n ^ (1 << i), 0] for i in range(L)])

    energy_ff, zz_ff, x_ff = free_fermion_reference(L, J, h)
    assert energy_ff == pytest.approx(energies[0], abs=1e-10)
    np.testing.assert_allclose(zz_ff, zz, atol=1e-10)
    assert x_ff == pytest.approx(x, abs=1e-10)
