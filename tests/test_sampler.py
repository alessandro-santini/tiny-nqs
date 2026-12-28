import jax
import jax.numpy as jnp
import numpy as np
import pytest
from exact import configurations
from helpers import open_gates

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
