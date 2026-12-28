"""Exact references for the tests: brute force on small chains, and freefermions."""

import numpy as np
from freefermions import CorrelationFunctions, XYHamiltonian, ground_state_energy_and_parity


def configurations(L):
    """All 2^L configurations, shape (2^L, L), entries +1 or -1. Bit i of the row index is spin i."""
    n = np.arange(2**L)
    return 1.0 - 2.0 * ((n[:, None] >> np.arange(L)) & 1)


def tfim_matrix(L, J, h):
    """Dense H = -J sum Z_i Z_{i+1} - h sum X_i (periodic) in the basis of `configurations(L)`."""
    sigma = configurations(L)
    H = np.diag(-J * np.sum(sigma * np.roll(sigma, -1, axis=1), axis=1))
    n = np.arange(2**L)
    for i in range(L):
        H[n, n ^ (1 << i)] -= h
    return H


def free_fermion_reference(L, J, h):
    """Exact ground state energy, <Z_i Z_j> matrix and <X> of the periodic chain.

    freefermions writes the chain as -Jx sum X X - hz sum Z, so its X is our Z
    and its Z is our X.
    """
    energy, _, parity = ground_state_energy_and_parity(XYHamiltonian, L, J, 0.0, h, pbc=True)
    H = XYHamiltonian(L, J, 0.0, h, pbc=True, parity=parity)
    corr = CorrelationFunctions(H, parity=parity)
    return energy, corr.xx_correlator_matrix().real, float(np.mean(corr.magnetization_z().real))
