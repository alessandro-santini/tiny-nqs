"""
tiny-nqs - a minimal neural quantum state in JAX.

Ground states of spin models with a transformer or RBM wave function, Metropolis
sampling and stochastic reconfiguration.

Modules:
- model: ViT and RBM wave functions
- sampler: Metropolis with single-spin flips or exchanges
- hamiltonian: local energy of two-body spin models on any lattice, and observables
- sr: stochastic reconfiguration in parameter space and in sample space (NTK)
- vmc: the optimization step, the training loop and measurements

Importing the package switches JAX to float64.
"""

from importlib.metadata import version as _version

import jax as _jax

from .hamiltonian import chain, spin_model, square, x_magnetization, zz_correlations
from .model import RBM, ViT, log_cosh
from .sampler import random_spins, sample, sweep
from .sr import cholesky, pinv_smooth, sr_update
from .vmc import log_derivatives, measure, run, vmc_step

_jax.config.update("jax_enable_x64", True)

__version__ = _version("tiny-nqs")

__all__ = [
    "RBM",
    "ViT",
    "chain",
    "cholesky",
    "log_cosh",
    "log_derivatives",
    "measure",
    "pinv_smooth",
    "random_spins",
    "run",
    "sample",
    "spin_model",
    "square",
    "sr_update",
    "sweep",
    "vmc_step",
    "x_magnetization",
    "zz_correlations",
]
