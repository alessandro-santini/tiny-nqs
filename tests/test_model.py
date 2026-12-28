import equinox as eqx
import jax
import jax.numpy as jnp
import pytest

from tiny_nqs.model import RBM, Block, ViT, log_cosh

L = 8


def models():
    key = jax.random.key(0)
    return [RBM(L, key=key), ViT(L, key=key)]


def test_log_cosh_matches_the_naive_formula():
    z = jnp.array([0.3 + 0.2j, -1.5 + 2.0j, 2.0 - 1.0j, -0.1 - 0.4j])
    assert jnp.allclose(log_cosh(z), jnp.log(jnp.cosh(z)))


def test_log_cosh_does_not_overflow():
    z = jnp.array([800.0 + 1.0j, -800.0 + 1.0j])
    expected = jnp.array([800.0 + 1.0j, 800.0 - 1.0j]) - jnp.log(2.0)
    assert jnp.allclose(log_cosh(z), expected)


@pytest.mark.parametrize("model", models(), ids=["rbm", "vit"])
def test_model_maps_a_configuration_to_a_complex_scalar(model):
    sigma = jnp.array([1.0, -1.0, 1.0, 1.0, -1.0, -1.0, 1.0, -1.0])
    log_psi = model(sigma)
    assert log_psi.shape == ()
    assert log_psi.dtype == jnp.complex128
    assert jnp.isfinite(log_psi)
    assert log_psi.imag != 0.0


@pytest.mark.parametrize("model", models(), ids=["rbm", "vit"])
def test_all_parameters_are_real_float64(model):
    leaves = jax.tree.leaves(eqx.filter(model, eqx.is_inexact_array))
    assert leaves
    assert all(leaf.dtype == jnp.float64 for leaf in leaves)


def test_vit_rejects_a_length_that_is_not_a_multiple_of_the_patch_size():
    with pytest.raises(ValueError, match="multiple"):
        ViT(7, key=jax.random.key(0), patch_size=2)


def test_encoder_block_starts_as_the_identity():
    block = Block(16, 2, key=jax.random.key(0))
    x = jax.random.normal(jax.random.key(1), (4, 16))
    assert jnp.array_equal(block(x), x)


def test_opening_the_gates_switches_the_block_on():
    block = Block(16, 2, key=jax.random.key(0))
    x = jax.random.normal(jax.random.key(1), (4, 16))
    ones = jnp.ones(16)
    attention_only = eqx.tree_at(lambda b: b.gate1, block, ones)
    both = eqx.tree_at(lambda b: (b.gate1, b.gate2), block, (ones, ones))
    assert not jnp.allclose(attention_only(x), x)
    assert not jnp.allclose(both(x), attention_only(x))
