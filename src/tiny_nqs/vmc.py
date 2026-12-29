"""Variational Monte Carlo: one optimization step, the training loop, and measurements."""

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import optax
from jax.flatten_util import ravel_pytree

from .hamiltonian import x_magnetization, zz_correlations
from .sampler import random_spins, sample
from .sr import sr_update


def log_derivatives(model, sigmas):
    """O[s, k] = d log psi(sigma_s) / d theta_k, shape (n_samples, P), complex.

    theta is the flattened vector of the real parameters of the model. Also
    returns the function that maps such a vector back to the parameter pytree.
    """
    params, static = eqx.partition(model, eqx.is_inexact_array)
    theta, unravel = ravel_pytree(params)

    def log_psi(theta, sigma):
        return eqx.combine(unravel(theta), static)(sigma)

    grad_re = jax.vmap(jax.grad(lambda t, s: log_psi(t, s).real), (None, 0))
    grad_im = jax.vmap(jax.grad(lambda t, s: log_psi(t, s).imag), (None, 0))
    return grad_re(theta, sigmas) + 1j * grad_im(theta, sigmas), unravel


@eqx.filter_jit
def vmc_step(
    model,
    sigmas,
    opt_state,
    key,
    *,
    optimizer,
    local_energy,
    n_sweeps=1,
    exchange=None,
    mode="ntk",
    solver="cholesky",
    diag_shift=1e-4,
):
    """Sample, estimate the energy and update the parameters once.

    `local_energy(model, sigma)` defines the Hamiltonian, see `spin_model`.
    Returns the new model, chains and optimizer state, and a dict of statistics.
    """
    sigmas, acceptance = sample(model, sigmas, key, n_sweeps, exchange)
    E = jax.vmap(lambda sigma: local_energy(model, sigma))(sigmas)
    O, unravel = log_derivatives(model, sigmas)
    dtheta = sr_update(O, E, mode=mode, solver=solver, diag_shift=diag_shift)
    updates, opt_state = optimizer.update(unravel(dtheta), opt_state)
    model = eqx.apply_updates(model, updates)
    stats = {
        "energy": jnp.mean(E).real,
        "error": jnp.std(E.real) / jnp.sqrt(E.shape[0]),
        "variance": jnp.var(E),
        "acceptance": acceptance,
    }
    return model, sigmas, opt_state, stats


def run(
    model,
    local_energy,
    key,
    *,
    L,
    n_chains=1024,
    n_steps=300,
    n_sweeps=1,
    exchange=None,
    learning_rate=0.03,
    mode="ntk",
    solver="cholesky",
    diag_shift=1e-4,
    log_every=0,
):
    """Optimize `model` towards the ground state of the Hamiltonian with local energy
    `local_energy(model, sigma)`, see `spin_model`. `L` is the number of spins.

    Returns the trained model, the final chains and the history: a dict of arrays
    of length n_steps with the keys "energy", "error", "variance", "acceptance".
    The learning rate follows a cosine decay from `learning_rate` to zero.
    The sampler flips single spins; with `exchange`, an array of bonds, it exchanges
    the spins of a bond and starts from zero magnetization (see `sweep`).
    `exchange` requires a Hamiltonian that conserves the magnetization. For
    `spin_model` this means hx = 0 and Jx = Jy on every bond. Otherwise the
    result is silently wrong.
    `diag_shift` is a number or a schedule, a function of the step such as
    `optax.exponential_decay(1e-2, n_steps, 1e-5)`.
    Raises FloatingPointError when the energy or the parameters stop being finite.
    """
    hint = 'try a larger diag_shift or solver="pinv_smooth"'
    optimizer = optax.sgd(optax.cosine_decay_schedule(learning_rate, n_steps))
    opt_state = optimizer.init(eqx.filter(model, eqx.is_inexact_array))
    key, k_init, k_thermalize = jax.random.split(key, 3)
    sigmas = random_spins(k_init, n_chains, L, zero_magnetization=exchange is not None)
    sigmas, _ = eqx.filter_jit(sample)(model, sigmas, k_thermalize, 10, exchange)

    history = []
    for step, k in enumerate(jax.random.split(key, n_steps)):
        shift = diag_shift(step) if callable(diag_shift) else diag_shift
        model, sigmas, opt_state, stats = vmc_step(
            model, sigmas, opt_state, k,
            optimizer=optimizer, local_energy=local_energy, n_sweeps=n_sweeps, exchange=exchange,
            mode=mode, solver=solver, diag_shift=jnp.asarray(shift),  # an array is not recompiled
        )  # fmt: skip
        history.append(stats)
        if not np.isfinite(stats["energy"]):
            raise FloatingPointError(f"the energy is not finite at step {step}: {hint}")
        if log_every and step % log_every == 0:
            print(f"step {step:4d}  E = {stats['energy']:.6f} ± {stats['error']:.6f}")
    # the energy of a step is computed before its update: check the last update too
    theta, _ = ravel_pytree(eqx.filter(model, eqx.is_inexact_array))
    if not jnp.all(jnp.isfinite(theta)):
        raise FloatingPointError(f"the parameters are not finite after the last step: {hint}")
    return model, sigmas, {k: np.array([s[k] for s in history]) for k in history[0]}


@eqx.filter_jit
def _measure_batch(model, local_energy, sigmas, key, n_sweeps, exchange):
    sigmas, _ = sample(model, sigmas, key, n_sweeps, exchange)
    E = jax.vmap(lambda sigma: local_energy(model, sigma))(sigmas)
    x = 0.0 if exchange is not None else x_magnetization(model, sigmas)
    return sigmas, E.real, zz_correlations(sigmas), x


def measure(model, local_energy, sigmas, key, *, n_batches=20, n_sweeps=2, exchange=None):
    """Energy, <Z_i Z_j> and <X> of a trained model, averaged over n_batches batches.

    Each batch advances the chains by n_sweeps sweeps. Returns a dict with
    "energy", "error", "zz" (L, L) and "x".

    The batches of one chain are correlated, the chains are independent. "error"
    is therefore the standard error over the chains of the energy of each chain,
    averaged over its batches.

    With `exchange` the magnetization is fixed, and <X> is exactly zero in such a
    sector: "x" is 0.0. The estimator is not used, because it flips one spin and
    so leaves the sector on which the wave function was optimized.
    `exchange` requires a Hamiltonian that conserves the magnetization. For
    `spin_model` this means hx = 0 and Jx = Jy on every bond. Otherwise the
    result is silently wrong.
    """
    energies, zz, x = [], [], []
    for k in jax.random.split(key, n_batches):
        sigmas, e, c, m = _measure_batch(model, local_energy, sigmas, k, n_sweeps, exchange)
        energies.append(e), zz.append(c), x.append(m)
    per_chain = np.mean(energies, axis=0)  # the energy of each chain, shape (n_chains,)
    return {
        "energy": float(np.mean(per_chain)),
        "error": float(np.std(per_chain, ddof=1) / np.sqrt(per_chain.size)),
        "zz": np.mean(zz, axis=0),
        "x": float(np.mean(x)),
    }
