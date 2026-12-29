import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import optax
import pytest
from exact import free_fermion_reference, spin_matrix
from helpers import open_gates
from jax.flatten_util import ravel_pytree

from tiny_nqs.hamiltonian import chain, spin_model, square
from tiny_nqs.model import RBM, ViT
from tiny_nqs.sampler import random_spins
from tiny_nqs.vmc import log_derivatives, measure, run

L, J, h = 6, 1.0, 1.0
ISING = spin_model(chain(L), Jz=-J, hx=-h)


def make(name, key):
    return RBM(L, key=key) if name == "rbm" else ViT(L, key=key)


@pytest.mark.parametrize("name", ["rbm", "vit"])
def test_log_derivatives_match_finite_differences(name):
    model = make(name, jax.random.key(6))
    if name == "vit":
        model = open_gates(model)  # otherwise the derivatives inside the blocks vanish
    sigmas = random_spins(jax.random.key(7), 3, L)
    O, unravel = log_derivatives(model, sigmas)

    params, static = eqx.partition(model, eqx.is_inexact_array)
    theta, _ = ravel_pytree(params)
    assert O.shape == (3, theta.size)

    def log_psi(t):
        return jax.vmap(eqx.combine(unravel(t), static))(sigmas)

    direction = jax.random.normal(jax.random.key(8), theta.shape)
    eps = 1e-6
    numeric = (log_psi(theta + eps * direction) - log_psi(theta - eps * direction)) / (2 * eps)
    assert jnp.allclose(O @ direction, numeric, rtol=1e-5, atol=1e-7)


@pytest.mark.parametrize(
    "name, mode, solver, tolerance",
    [
        ("rbm", "ntk", "cholesky", 1e-3),
        ("rbm", "sr", "pinv_smooth", 1e-3),
        ("vit", "ntk", "cholesky", 5e-3),
    ],
)
def test_run_reaches_the_free_fermion_ground_state(name, mode, solver, tolerance):
    k_model, k_run, k_measure = jax.random.split(jax.random.key(0), 3)
    model, sigmas, history = run(
        make(name, k_model), ISING, k_run, L=L,
        n_chains=256, n_steps=200, mode=mode, solver=solver,
    )  # fmt: skip
    assert set(history) == {"energy", "error", "variance", "acceptance"}
    assert history["energy"].shape == (200,)
    assert np.all(np.isfinite(history["energy"]))
    assert sigmas.shape == (256, L)

    result = measure(model, ISING, sigmas, k_measure)
    energy, zz, x = free_fermion_reference(L, J, h)
    assert result["energy"] == pytest.approx(energy, rel=tolerance)
    np.testing.assert_allclose(result["zz"], zz, atol=0.08)
    assert result["x"] == pytest.approx(x, abs=0.05)


def test_run_accepts_a_schedule_for_the_diagonal_shift():
    k_model, k_run, k_measure = jax.random.split(jax.random.key(0), 3)
    schedule = optax.exponential_decay(1e-2, transition_steps=200, decay_rate=1e-2)
    model, sigmas, history = run(
        RBM(L, key=k_model), ISING, k_run, L=L, n_chains=256, n_steps=200, diag_shift=schedule
    )
    assert np.all(np.isfinite(history["energy"]))

    result = measure(model, ISING, sigmas, k_measure)
    energy, _, _ = free_fermion_reference(L, J, h)
    assert result["energy"] == pytest.approx(energy, rel=1e-3)


def test_run_reaches_the_ground_state_of_the_ising_square_lattice():
    bonds, couplings = square(3, 3), {"Jz": -1.0, "hx": -3.0}
    local_energy = spin_model(bonds, **couplings)
    k_model, k_run, k_measure = jax.random.split(jax.random.key(0), 3)
    model, sigmas, _ = run(RBM(9, key=k_model), local_energy, k_run, L=9, n_chains=256, n_steps=200)
    result = measure(model, local_energy, sigmas, k_measure)
    energy = np.linalg.eigvalsh(spin_matrix(9, bonds, **couplings))[0]
    assert result["energy"] == pytest.approx(energy, rel=1e-3)


def test_run_with_exchange_moves_reaches_the_heisenberg_ground_state():
    # H = sum (-XX - YY + ZZ): the antiferromagnetic Heisenberg chain after a rotation of
    # one sublattice, which makes the ground state positive. It conserves the magnetization.
    bonds, couplings = chain(L), {"Jx": -1.0, "Jy": -1.0, "Jz": 1.0}
    local_energy = spin_model(bonds, **couplings)
    k_model, k_run, k_measure = jax.random.split(jax.random.key(0), 3)
    model, sigmas, history = run(
        RBM(L, key=k_model), local_energy, k_run, L=L, n_chains=256, n_steps=200, exchange=bonds
    )
    assert np.all(np.isfinite(history["energy"]))
    assert np.all(np.asarray(sigmas).sum(axis=1) == 0.0)

    result = measure(model, local_energy, sigmas, k_measure, exchange=bonds)
    energy = np.linalg.eigvalsh(spin_matrix(L, bonds, **couplings))[0]
    assert result["energy"] == pytest.approx(energy, rel=1e-3)


def test_measure_error_is_the_standard_error_over_chains():
    # With n_sweeps=0 the chains do not move, so every batch repeats the same values:
    # each chain has one energy, and the error is the standard error over the chains.
    sigmas = random_spins(jax.random.key(1), 50, L)
    model = RBM(L, key=jax.random.key(0))
    result = measure(
        model, lambda model, sigma: jnp.sum(sigma) + 0j, sigmas, jax.random.key(2), n_sweeps=0
    )
    per_chain = np.asarray(sigmas).sum(axis=1)
    assert result["energy"] == pytest.approx(per_chain.mean())
    assert result["error"] == pytest.approx(per_chain.std(ddof=1) / np.sqrt(50))


def test_measure_returns_zero_x_magnetization_with_exchange_moves():
    bonds = chain(L)
    local_energy = spin_model(bonds, Jx=-1.0, Jy=-1.0, Jz=1.0)
    sigmas = random_spins(jax.random.key(1), 50, L, zero_magnetization=True)
    result = measure(
        RBM(L, key=jax.random.key(0)), local_energy, sigmas, jax.random.key(2),
        n_batches=2, exchange=bonds,
    )  # fmt: skip
    assert result["x"] == 0.0


def test_run_stops_when_the_energy_is_not_finite():
    # without regularization the matrix of the solve is singular and Cholesky returns NaN
    with pytest.raises(FloatingPointError, match="step 1: try a larger diag_shift"):
        run(
            RBM(L, key=jax.random.key(0)), ISING, jax.random.key(1), L=L,
            n_chains=256, n_steps=5, diag_shift=0.0, solver="cholesky",
        )  # fmt: skip


def test_run_checks_the_parameters_after_the_last_step():
    # the energy of a step is computed before its update, so the only step looks fine
    with pytest.raises(FloatingPointError, match="parameters are not finite"):
        run(
            RBM(L, key=jax.random.key(0)), ISING, jax.random.key(1), L=L,
            n_chains=256, n_steps=1, diag_shift=0.0, solver="cholesky",
        )  # fmt: skip
