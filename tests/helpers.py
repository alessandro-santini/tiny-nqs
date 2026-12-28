"""Helpers shared by the tests."""

import equinox as eqx
import jax.numpy as jnp


def open_gates(vit):
    """The same ViT with every gate set to one, so that its encoder blocks act."""

    def gates(model):
        return [gate for block in model.blocks for gate in (block.gate1, block.gate2)]

    return eqx.tree_at(gates, vit, [jnp.ones_like(gate) for gate in gates(vit)])
