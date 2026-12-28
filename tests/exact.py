"""Exact references for the tests: brute force on small systems, and freefermions."""

import numpy as np
from freefermions import CorrelationFunctions, XYHamiltonian, ground_state_energy_and_parity

PAULI = {
    "x": np.array([[0, 1], [1, 0]], dtype=complex),
    "y": np.array([[0, -1j], [1j, 0]]),
    "z": np.diag([1.0 + 0j, -1.0]),
}


def configurations(L):
    """All 2^L configurations, shape (2^L, L), entries +1 or -1. Bit i of the row index is spin i."""
    n = np.arange(2**L)
    return 1.0 - 2.0 * ((n[:, None] >> np.arange(L)) & 1)


def _operator(L, paulis):
    """Tensor product of the Pauli matrices `paulis` (site -> "x", "y" or "z") and identities.

    Site 0 is the last factor, so that the basis is the one of `configurations(L)`.
    """
    out = np.ones((1, 1), dtype=complex)
    for site in reversed(range(L)):
        out = np.kron(out, PAULI[paulis[site]] if site in paulis else np.eye(2))
    return out


def spin_matrix(L, bonds, Jx=0.0, Jy=0.0, Jz=0.0, hx=0.0, hz=0.0):
    """Dense sum_<ij> (Jx XX + Jy YY + Jz ZZ) + sum_i (hx X_i + hz Z_i), built from Kronecker products."""
    bonds = np.asarray(bonds)
    H = np.zeros((2**L, 2**L), dtype=complex)
    for pauli, J in (("x", Jx), ("y", Jy), ("z", Jz)):
        for (i, j), J_bond in zip(bonds, np.broadcast_to(J, len(bonds)), strict=True):
            H += J_bond * _operator(L, {int(i): pauli, int(j): pauli})
    for pauli, h in (("x", hx), ("z", hz)):
        for i, h_site in enumerate(np.broadcast_to(h, L)):
            H += h_site * _operator(L, {i: pauli})
    assert np.allclose(H.imag, 0.0)
    return H.real


def free_fermion_reference(L, J, h):
    """Exact ground state energy, <Z_i Z_j> matrix and <X> of the periodic Ising chain
    H = -J sum Z_i Z_{i+1} - h sum X_i.

    freefermions writes the chain as -Jx sum X X - hz sum Z, so its X is our Z
    and its Z is our X.
    """
    energy, _, parity = ground_state_energy_and_parity(XYHamiltonian, L, J, 0.0, h, pbc=True)
    H = XYHamiltonian(L, J, 0.0, h, pbc=True, parity=parity)
    corr = CorrelationFunctions(H, parity=parity)
    return energy, corr.xx_correlator_matrix().real, float(np.mean(corr.magnetization_z().real))
