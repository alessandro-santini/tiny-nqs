import jax
import jax.numpy as jnp
import numpy as np
import pytest
from exact import configurations
from helpers import open_gates

from tiny_nqs.hamiltonian import chain
from tiny_nqs.model import RBM, ViT
from tiny_nqs.sampler import random_spins, sample, sweep

L = 4


def models():
    key = jax.random.key(4)
    return [RBM(L, key=key, scale=0.5), open_gates(ViT(L, key=key))]


def test_random_spins_are_plus_or_minus_one():
    sigmas = random_spins(jax.random.key(0), 100, L)
    assert sigmas.shape == (100, L)
    assert jnp.all(jnp.abs(sigmas) == 1.0)
    assert jnp.abs(jnp.mean(sigmas)) < 0.3


def test_sweep_returns_a_configuration_and_an_acceptance_rate():
    model = models()[0]
    sigma, rate = sweep(model, jnp.ones(L), jax.random.key(0))
    assert sigma.shape == (L,)
    assert jnp.all(jnp.abs(sigma) == 1.0)
    assert 0.0 <= rate <= 1.0


@pytest.mark.parametrize("model", models(), ids=["rbm", "vit"])
def test_samples_follow_the_born_distribution(model):
    n_chains = 20000
    k_init, k_sample = jax.random.split(jax.random.key(5))
    sigmas, rate = jax.jit(lambda s, k: sample(model, s, k, 20))(
        random_spins(k_init, n_chains, L), k_sample
    )
    assert 0.0 < rate < 1.0

    index = np.asarray((sigmas < 0) @ (1 << jnp.arange(L)))  # row index in configurations(L)
    frequencies = np.bincount(index, minlength=2**L) / n_chains
    weights = np.exp(2.0 * np.asarray(jax.vmap(model)(jnp.asarray(configurations(L)))).real)
    probabilities = weights / weights.sum()
    assert probabilities.max() > 2.0 * probabilities.min()  # the target is not uniform
    np.testing.assert_allclose(frequencies, probabilities, atol=0.012)


def test_random_spins_with_zero_magnetization():
    sigmas = random_spins(jax.random.key(0), 100, 6, zero_magnetization=True)
    assert sigmas.shape == (100, 6)
    assert jnp.all(jnp.abs(sigmas) == 1.0)
    assert jnp.all(jnp.sum(sigmas, axis=1) == 0.0)
    assert len({tuple(row) for row in np.asarray(sigmas).tolist()}) > 10  # not all the same


def test_exchange_moves_conserve_the_magnetization():
    model = RBM(6, key=jax.random.key(4), scale=0.5)
    start = random_spins(jax.random.key(1), 200, 6, zero_magnetization=True)
    sigmas, rate = jax.jit(lambda s, k: sample(model, s, k, 5, chain(6)))(start, jax.random.key(2))
    assert jnp.all(jnp.sum(sigmas, axis=1) == 0.0)
    assert not jnp.array_equal(sigmas, start)
    assert 0.0 < rate <= 1.0


def test_exchange_samples_follow_the_born_distribution_at_zero_magnetization():
    model = RBM(L, key=jax.random.key(4), scale=0.5)
    n_chains = 20000
    k_init, k_sample = jax.random.split(jax.random.key(5))
    start = random_spins(k_init, n_chains, L, zero_magnetization=True)
    sigmas, _ = jax.jit(lambda s, k: sample(model, s, k, 20, chain(L)))(start, k_sample)

    index = np.asarray((sigmas < 0) @ (1 << jnp.arange(L)))
    frequencies = np.bincount(index, minlength=2**L) / n_chains
    all_sigma = configurations(L)
    weights = np.exp(2.0 * np.asarray(jax.vmap(model)(jnp.asarray(all_sigma))).real)
    weights = np.where(all_sigma.sum(axis=1) == 0, weights, 0.0)  # the 6 states of the sector
    probabilities = weights / weights.sum()
    assert np.count_nonzero(probabilities) == 6
    np.testing.assert_allclose(frequencies, probabilities, atol=0.015)
