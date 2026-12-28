from importlib.metadata import version

import jax.numpy as jnp

import tiny_nqs


def test_version_comes_from_the_package_metadata():
    assert tiny_nqs.__version__ == version("tiny-nqs")


def test_public_api():
    for name in tiny_nqs.__all__:
        assert hasattr(tiny_nqs, name), name


def test_float64_is_enabled():
    assert jnp.ones(1).dtype == jnp.float64
