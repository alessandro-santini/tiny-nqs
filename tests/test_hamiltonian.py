import jax
import jax.numpy as jnp
import numpy as np
import pytest
from exact import configurations, tfim_matrix
from helpers import open_gates

from tiny_nqs.hamiltonian import local_energy, x_magnetization, zz_correlations
from tiny_nqs.model import RBM, ViT

L, J, h = 6, 1.0, 0.7


def models():
    key = jax.random.key(1)
    return [RBM(L, key=key, scale=0.3), open_gates(ViT(L, key=key))]


@pytest.mark.parametrize("model", models(), ids=["rbm", "vit"])
def test_local_energy_is_H_psi_over_psi(model):
    sigma = jnp.asarray(configurations(L))
    psi = np.exp(np.asarray(jax.vmap(model)(sigma)))
    e_loc = jax.vmap(lambda s: local_energy(model, s, J, h))(sigma)
    np.testing.assert_allclose(e_loc, tfim_matrix(L, J, h) @ psi / psi, rtol=1e-10)


@pytest.mark.parametrize("model", models(), ids=["rbm", "vit"])
def test_x_magnetization_on_all_configurations_is_exact_for_uniform_weights(model):
    # With every configuration given once, the estimator is the plain average of
    # psi(flipped) / psi, which is computed here from the full vector.
    sigma = jnp.asarray(configurations(L))
    psi = np.exp(np.asarray(jax.vmap(model)(sigma)))
    n = np.arange(2**L)
    expected = np.mean([psi[n ^ (1 << i)] / psi for i in range(L)]).real
    assert x_magnetization(model, sigma) == pytest.approx(expected, rel=1e-10)


def test_zz_correlations_of_two_known_samples():
    sigmas = jnp.array([[1.0, 1.0, -1.0], [1.0, -1.0, -1.0]])
    expected = jnp.array([[1.0, 0.0, -1.0], [0.0, 1.0, 0.0], [-1.0, 0.0, 1.0]])
    assert jnp.allclose(zz_correlations(sigmas), expected)
