"""tiny-nqs - a minimal neural quantum state in JAX.

Importing the package switches JAX to float64.
"""

from importlib.metadata import version as _version

import jax as _jax

_jax.config.update("jax_enable_x64", True)

__version__ = _version("tiny-nqs")
