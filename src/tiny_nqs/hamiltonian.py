"""Transverse-field Ising chain H = -J sum_i Z_i Z_{i+1} - h sum_i X_i, periodic boundaries.

Configurations are in the Z basis. Every function takes the wave function as a
callable `model(sigma) -> log psi(sigma)`.
"""

import jax
import jax.numpy as jnp


def _flip_ratios(model, sigma):
    """psi(sigma with spin i flipped) / psi(sigma) for every site i, shape (L,)."""
    flipped = sigma * (1.0 - 2.0 * jnp.eye(sigma.shape[0]))  # row i has spin i flipped
    return jnp.exp(jax.vmap(model)(flipped) - model(sigma))


def local_energy(model, sigma, J, h):
    """E_loc(sigma) = <sigma|H|psi> / <sigma|psi> for one configuration."""
    zz = jnp.sum(sigma * jnp.roll(sigma, -1))
    return -J * zz - h * jnp.sum(_flip_ratios(model, sigma))


def zz_correlations(sigmas):
    """<Z_i Z_j> estimated from samples of shape (n_samples, L). Returns an (L, L) matrix."""
    return sigmas.T @ sigmas / sigmas.shape[0]


def x_magnetization(model, sigmas):
    """<X_i> averaged over sites, estimated from samples of shape (n_samples, L)."""
    return jnp.mean(jax.vmap(lambda sigma: _flip_ratios(model, sigma))(sigmas)).real
