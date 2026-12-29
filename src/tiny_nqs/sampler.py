"""Metropolis sampling of |psi(sigma)|^2 on independent chains.

A proposal flips one spin, or exchanges the two spins of a bond. The exchange
conserves the magnetization, as needed for models that conserve it.
"""

import jax
import jax.numpy as jnp


def random_spins(key, n_chains, L, zero_magnetization=False):
    """Random configurations, shape (n_chains, L), entries +1 or -1.

    With `zero_magnetization`, each has as many +1 as -1 (L even), in random positions.
    """
    if zero_magnetization:
        half = jnp.where(jnp.arange(L) < L // 2, 1.0, -1.0)
        keys = jax.random.split(key, n_chains)
        return jax.vmap(lambda k: jax.random.permutation(k, half))(keys)
    return 2.0 * jax.random.bernoulli(key, 0.5, (n_chains, L)) - 1.0


def sweep(model, sigma, key, exchange=None):
    """L Metropolis proposals on one chain. Returns the new chain and the acceptance rate.

    A proposal flips a random spin. With `exchange`, an integer array of bonds of
    shape (n_bonds, 2), it exchanges the two spins of a random bond instead.
    Exchanging two equal spins changes nothing and counts as accepted, so the
    acceptance rate is higher than the rate of actual moves.

    `exchange` requires a Hamiltonian that conserves the magnetization. For
    `spin_model` this means hx = 0 and Jx = Jy on every bond. Otherwise the
    result is silently wrong.
    """
    L = sigma.shape[0]
    k_sites, k_uniform = jax.random.split(key)
    if exchange is None:
        sites = jax.random.randint(k_sites, (L, 1), 0, L)
    else:
        sites = exchange[jax.random.randint(k_sites, (L,), 0, exchange.shape[0])]
    log_u = jnp.log(jax.random.uniform(k_uniform, (L,)))

    def proposal(carry, x):
        sigma, log_psi, accepted = carry
        site, log_u = x
        new_spins = -sigma[site] if exchange is None else sigma[site[::-1]]
        new_sigma = sigma.at[site].set(new_spins)
        new_log_psi = model(new_sigma)
        accept = log_u < 2.0 * (new_log_psi - log_psi).real  # |psi'/psi|^2
        sigma = jnp.where(accept, new_sigma, sigma)
        log_psi = jnp.where(accept, new_log_psi, log_psi)
        return (sigma, log_psi, accepted + accept), None

    (sigma, _, accepted), _ = jax.lax.scan(proposal, (sigma, model(sigma), 0.0), (sites, log_u))
    return sigma, accepted / L


def sample(model, sigmas, key, n_sweeps=1, exchange=None):
    """Advance every chain of `sigmas` (n_chains, L) by n_sweeps sweeps.

    Returns the new configurations and the mean acceptance rate. `exchange` is
    passed to `sweep`.
    """

    def chain(sigma, key):
        sigma, rates = jax.lax.scan(
            lambda s, k: sweep(model, s, k, exchange), sigma, jax.random.split(key, n_sweeps)
        )
        return sigma, jnp.mean(rates)

    sigmas, rates = jax.vmap(chain)(sigmas, jax.random.split(key, sigmas.shape[0]))
    return sigmas, jnp.mean(rates)
