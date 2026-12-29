"""Variational wave functions: a vision transformer and a restricted Boltzmann machine.

Both map one spin configuration `sigma` of shape (L,), with entries +1 or -1, to
the complex number log psi(sigma). For the ViT on an Lx x Ly lattice, `sigma` is
the lattice stored row by row, of shape (Lx * Ly,). Batches are handled by the caller with
`jax.vmap`. All parameters are real. The RBM stores a complex weight as an array
whose leading axis holds its real and imaginary parts; the ViT builds the real
and imaginary parts of its output from two real projections.
"""

import math
import numbers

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


def patches(sigma, shape, patch_size):
    """Split a configuration into patches, one per row of the result.

    `shape` is (L,) for a chain, cut into segments of `patch_size` spins, or
    (Lx, Ly) for a lattice stored row by row, cut into `patch_size` x `patch_size`
    blocks.
    """
    b = patch_size
    if len(shape) == 1:
        return sigma.reshape(-1, b)
    Lx, Ly = shape
    return sigma.reshape(Lx // b, b, Ly // b, b).transpose(0, 2, 1, 3).reshape(-1, b * b)


class Block(eqx.Module):
    """Pre-LayerNorm encoder block: self-attention and an MLP, each with a residual.

    Each branch is multiplied by a gate that starts at zero: the block starts as
    the identity, and the optimization opens it by moving the gates.
    """

    norm1: eqx.nn.LayerNorm
    attention: eqx.nn.MultiheadAttention
    gate1: jax.Array  # (d_model,)
    norm2: eqx.nn.LayerNorm
    mlp: eqx.nn.MLP
    gate2: jax.Array  # (d_model,)

    def __init__(self, d_model, n_heads, *, key):
        k1, k2 = jax.random.split(key)
        self.norm1 = eqx.nn.LayerNorm(d_model)
        self.attention = eqx.nn.MultiheadAttention(n_heads, d_model, key=k1)
        self.gate1 = jnp.zeros(d_model)
        self.norm2 = eqx.nn.LayerNorm(d_model)
        self.mlp = eqx.nn.MLP(
            d_model, d_model, 2 * d_model, depth=1, activation=jax.nn.gelu, key=k2
        )
        self.gate2 = jnp.zeros(d_model)

    def __call__(self, x):  # x: (n_patches, d_model)
        y = jax.vmap(self.norm1)(x)
        x = x + self.gate1 * self.attention(y, y, y)
        return x + self.gate2 * jax.vmap(self.mlp)(jax.vmap(self.norm2)(x))


class ViT(eqx.Module):
    """Vision transformer on patches of spins, with a complex log-cosh output layer.

    `L` is the length of a chain, or (Lx, Ly) for a lattice cut into square
    patches. The output head sums the patches, normalizes the sum, and projects it twice:
    the two projections, each normalized, are the real and imaginary parts of
    the arguments of log cosh.
    """

    shape: tuple[int, ...]
    patch_size: int
    embed: eqx.nn.Linear
    positions: jax.Array  # (number of patches, d_model)
    blocks: list[Block]
    norm: eqx.nn.LayerNorm
    head_re: eqx.nn.Linear
    head_im: eqx.nn.Linear
    norm_re: eqx.nn.LayerNorm
    norm_im: eqx.nn.LayerNorm

    def __init__(self, L, *, key, patch_size=2, d_model=16, n_heads=2, n_layers=2, n_hidden=16):
        shape = (int(L),) if isinstance(L, numbers.Integral) else tuple(int(n) for n in L)
        if len(shape) > 2:
            raise ValueError(f"the lattice must have one or two dimensions, got {shape}")
        if any(n % patch_size for n in shape):
            raise ValueError(f"L = {L} is not a multiple of patch_size = {patch_size}")
        n_patches = math.prod(n // patch_size for n in shape)
        k_embed, k_pos, k_re, k_im, *k_blocks = jax.random.split(key, 4 + n_layers)
        self.shape = shape
        self.patch_size = patch_size
        self.embed = eqx.nn.Linear(patch_size ** len(shape), d_model, key=k_embed)
        self.positions = 0.01 * jax.random.normal(k_pos, (n_patches, d_model))
        self.blocks = [Block(d_model, n_heads, key=k) for k in k_blocks]
        self.norm = eqx.nn.LayerNorm(d_model)
        self.head_re = eqx.nn.Linear(d_model, n_hidden, key=k_re)
        self.head_im = eqx.nn.Linear(d_model, n_hidden, key=k_im)
        self.norm_re = eqx.nn.LayerNorm(n_hidden)
        # start with small phases: the imaginary parts are 0.01 times a normalized vector
        norm_im = eqx.nn.LayerNorm(n_hidden)
        self.norm_im = eqx.tree_at(lambda n: n.weight, norm_im, 0.01 * norm_im.weight)

    def __call__(self, sigma):
        x = jax.vmap(self.embed)(patches(sigma, self.shape, self.patch_size)) + self.positions
        for block in self.blocks:
            x = block(x)
        z = self.norm(jnp.sum(x, axis=0))
        out = self.norm_re(self.head_re(z)) + 1j * self.norm_im(self.head_im(z))
        return jnp.sum(log_cosh(out))
