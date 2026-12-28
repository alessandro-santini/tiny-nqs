"""Single-spin-flip Metropolis sampling of |psi(sigma)|^2 on independent chains."""

import jax
import jax.numpy as jnp


def random_spins(key, n_chains, L):
    """Uniformly random configurations, shape (n_chains, L), entries +1 or -1."""
    return 2.0 * jax.random.bernoulli(key, 0.5, (n_chains, L)) - 1.0


def sweep(model, sigma, key):
    """L Metropolis proposals on one chain. Returns the new chain and the acceptance rate."""
    L = sigma.shape[0]
    k_sites, k_uniform = jax.random.split(key)
    sites = jax.random.randint(k_sites, (L,), 0, L)
    log_u = jnp.log(jax.random.uniform(k_uniform, (L,)))

    def proposal(carry, x):
        sigma, log_psi, accepted = carry
        site, log_u = x
        new_sigma = sigma.at[site].multiply(-1.0)
        new_log_psi = model(new_sigma)
        accept = log_u < 2.0 * (new_log_psi - log_psi).real  # |psi'/psi|^2
        sigma = jnp.where(accept, new_sigma, sigma)
        log_psi = jnp.where(accept, new_log_psi, log_psi)
        return (sigma, log_psi, accepted + accept), None

    (sigma, _, accepted), _ = jax.lax.scan(proposal, (sigma, model(sigma), 0.0), (sites, log_u))
    return sigma, accepted / L


def sample(model, sigmas, key, n_sweeps=1):
    """Advance every chain of `sigmas` (n_chains, L) by n_sweeps sweeps.

    Returns the new configurations and the mean acceptance rate.
    """

    def chain(sigma, key):
        sigma, rates = jax.lax.scan(
            lambda s, k: sweep(model, s, k), sigma, jax.random.split(key, n_sweeps)
        )
        return sigma, jnp.mean(rates)

    sigmas, rates = jax.vmap(chain)(sigmas, jax.random.split(key, sigmas.shape[0]))
    return sigmas, jnp.mean(rates)
