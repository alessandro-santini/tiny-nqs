"""The convention mapping between this package and freefermions."""

import numpy as np
import pytest
from exact import configurations, free_fermion_reference, spin_matrix
from freefermions import XYHamiltonian, ground_state_energy_and_parity

from tiny_nqs.hamiltonian import chain


@pytest.mark.parametrize("h", [0.5, 1.0, 2.0])
def test_freefermions_matches_exact_diagonalization(h):
    L, J = 8, 1.0
    energies, states = np.linalg.eigh(spin_matrix(L, chain(L), Jz=-J, hx=-h))
    probabilities = states[:, 0] ** 2
    sigma = configurations(L)
    zz = np.einsum("s,si,sj->ij", probabilities, sigma, sigma)
    n = np.arange(2**L)
    x = np.mean([states[:, 0] @ states[n ^ (1 << i), 0] for i in range(L)])

    energy_ff, zz_ff, x_ff = free_fermion_reference(L, J, h)
    assert energy_ff == pytest.approx(energies[0], abs=1e-10)
    np.testing.assert_allclose(zz_ff, zz, atol=1e-10)
    assert x_ff == pytest.approx(x, abs=1e-10)


def test_xy_chain_matches_freefermions_in_its_own_basis():
    # freefermions: H = - sum (Jx X X + Jy Y Y) - hz sum Z
    L, Jx, Jy, hz = 8, 1.0, 0.5, 0.8
    energy = np.linalg.eigvalsh(spin_matrix(L, chain(L), Jx=-Jx, Jy=-Jy, hz=-hz))[0]
    energy_ff, _, _ = ground_state_energy_and_parity(XYHamiltonian, L, Jx, Jy, hz, pbc=True)
    assert energy_ff == pytest.approx(energy, abs=1e-10)
