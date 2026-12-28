"""Variational wave functions: a vision transformer and a restricted Boltzmann machine.

Both map one spin configuration `sigma` of shape (L,), with entries +1 or -1, to
the complex number log psi(sigma). Batches are handled by the caller with
`jax.vmap`. All parameters are real: a complex weight is stored as an array whose
leading axis holds its real and imaginary parts.
"""

import equinox as eqx
import jax
import jax.numpy as jnp


def log_cosh(z):
    """log(cosh(z)) for complex z, without overflow at large |Re z|."""
    z = jnp.where(z.real < 0, -z, z)  # cosh is even
    return z + jnp.log1p(jnp.exp(-2.0 * z)) - jnp.log(2.0)


def _complex(x):
    return x[0] + 1j * x[1]


class RBM(eqx.Module):
    """log psi = a . sigma + sum_j log cosh(b_j + W_j . sigma), with alpha * L hidden units."""

    a: jax.Array  # (2, L)
    b: jax.Array  # (2, alpha * L)
    W: jax.Array  # (2, alpha * L, L)

    def __init__(self, L, *, key, alpha=2, scale=0.01):
        ka, kb, kW = jax.random.split(key, 3)
        self.a = scale * jax.random.normal(ka, (2, L))
        self.b = scale * jax.random.normal(kb, (2, alpha * L))
        self.W = scale * jax.random.normal(kW, (2, alpha * L, L))

    def __call__(self, sigma):
        a, b, W = _complex(self.a), _complex(self.b), _complex(self.W)
        return a @ sigma + jnp.sum(log_cosh(b + W @ sigma))


class Block(eqx.Module):
    """Pre-LayerNorm encoder block: self-attention and an MLP, each with a residual."""

    norm1: eqx.nn.LayerNorm
    attention: eqx.nn.MultiheadAttention
    norm2: eqx.nn.LayerNorm
    mlp: eqx.nn.MLP

    def __init__(self, d_model, n_heads, *, key):
        k1, k2 = jax.random.split(key)
        self.norm1 = eqx.nn.LayerNorm(d_model)
        self.attention = eqx.nn.MultiheadAttention(n_heads, d_model, key=k1)
        self.norm2 = eqx.nn.LayerNorm(d_model)
        self.mlp = eqx.nn.MLP(
            d_model, d_model, 2 * d_model, depth=1, activation=jax.nn.gelu, key=k2
        )

    def __call__(self, x):  # x: (n_patches, d_model)
        y = jax.vmap(self.norm1)(x)
        x = x + self.attention(y, y, y)
        return x + jax.vmap(self.mlp)(jax.vmap(self.norm2)(x))


class ViT(eqx.Module):
    """Vision transformer on patches of spins, with a complex log-cosh output layer."""

    patch_size: int
    embed: eqx.nn.Linear
    positions: jax.Array  # (L / patch_size, d_model)
    blocks: list[Block]
    norm: eqx.nn.LayerNorm
    head_W: jax.Array  # (2, n_hidden, d_model)
    head_b: jax.Array  # (2, n_hidden)

    def __init__(
        self, L, *, key, patch_size=2, d_model=16, n_heads=2, n_layers=2, n_hidden=16, scale=0.01
    ):
        if L % patch_size:
            raise ValueError(f"L = {L} is not a multiple of patch_size = {patch_size}")
        k_embed, k_pos, k_W, k_b, *k_blocks = jax.random.split(key, 4 + n_layers)
        self.patch_size = patch_size
        self.embed = eqx.nn.Linear(patch_size, d_model, key=k_embed)
        self.positions = scale * jax.random.normal(k_pos, (L // patch_size, d_model))
        self.blocks = [Block(d_model, n_heads, key=k) for k in k_blocks]
        self.norm = eqx.nn.LayerNorm(d_model)
        self.head_W = scale * jax.random.normal(k_W, (2, n_hidden, d_model))
        self.head_b = scale * jax.random.normal(k_b, (2, n_hidden))

    def __call__(self, sigma):
        x = jax.vmap(self.embed)(sigma.reshape(-1, self.patch_size)) + self.positions
        for block in self.blocks:
            x = block(x)
        z = jnp.sum(jax.vmap(self.norm)(x), axis=0)
        return jnp.sum(log_cosh(_complex(self.head_W) @ z + _complex(self.head_b)))
