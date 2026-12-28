"""Local energies and observables of spin-1/2 models, for configurations in the Z basis.

A Hamiltonian enters the optimization through its local energy, a function
`local_energy(model, sigma) -> <sigma|H|psi> / <sigma|psi>` of the wave function
`model(sigma) -> log psi(sigma)` and of one configuration. `spin_model` builds it
for two-body models on any set of bonds.
"""

import jax
import jax.numpy as jnp
import numpy as np


def chain(L):
    """Bonds (i, i + 1) of a periodic chain of L >= 3 sites, shape (L, 2)."""
    site = jnp.arange(L)
    return jnp.stack([site, (site + 1) % L], axis=1)


def square(Lx, Ly):
    """Nearest-neighbour bonds of a periodic Lx x Ly lattice (Lx, Ly >= 3), shape (2 Lx Ly, 2).

    The sites are numbered row by row, as in the configurations of the ViT.
    """
    site = jnp.arange(Lx * Ly).reshape(Lx, Ly)
    neighbours = (jnp.roll(site, -1, axis=1), jnp.roll(site, -1, axis=0))
    return jnp.concatenate([jnp.stack([site, n], axis=-1).reshape(-1, 2) for n in neighbours])


def _flipped(sigma, sites):
    """One configuration per row of `sites` (n, k): sigma with those k spins flipped."""
    rows = jnp.arange(sites.shape[0])[:, None]
    mask = jnp.zeros((sites.shape[0], sigma.shape[0])).at[rows, sites].set(1.0)
    return sigma * (1.0 - 2.0 * mask)


def _single_flip_ratios(model, sigma):
    """psi(sigma with spin i flipped) / psi(sigma) for every site i, shape (L,)."""
    flipped = _flipped(sigma, jnp.arange(sigma.shape[0])[:, None])
    return jnp.exp(jax.vmap(model)(flipped) - model(sigma))


def spin_model(bonds, *, Jx=0.0, Jy=0.0, Jz=0.0, hx=0.0, hz=0.0):
    """Local energy of

        H = sum_<ij> (Jx X_i X_j + Jy Y_i Y_j + Jz Z_i Z_j) + sum_i (hx X_i + hz Z_i).

    `bonds` is an integer array of shape (n_bonds, 2), for example `chain(L)` or
    `square(Lx, Ly)`. Each coupling is a number, or an array with one entry per
    bond (Jx, Jy, Jz) or per site (hx, hz). The transverse-field Ising model
    -J sum ZZ - h sum X is `spin_model(bonds, Jz=-J, hx=-h)`.
    """
    i, j = bonds[:, 0], bonds[:, 1]

    def local_energy(model, sigma):
        zz = sigma[i] * sigma[j]
        energy = jnp.sum(Jz * zz) + jnp.sum(hz * sigma)
        if np.any(hx):  # X_i flips spin i
            energy += jnp.sum(hx * _single_flip_ratios(model, sigma))
        if np.any(Jx) or np.any(Jy):  # X_i X_j and Y_i Y_j flip spins i and j
            ratios = jnp.exp(jax.vmap(model)(_flipped(sigma, bonds)) - model(sigma))
            energy += jnp.sum((Jx - Jy * zz) * ratios)
        return energy

    return local_energy


def zz_correlations(sigmas):
    """<Z_i Z_j> estimated from samples of shape (n_samples, L). Returns an (L, L) matrix."""
    return sigmas.T @ sigmas / sigmas.shape[0]


def x_magnetization(model, sigmas):
    """<X_i> averaged over sites, estimated from samples of shape (n_samples, L)."""
    return jnp.mean(jax.vmap(lambda sigma: _single_flip_ratios(model, sigma))(sigmas)).real
