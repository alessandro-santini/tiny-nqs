import jax
import jax.numpy as jnp
import pytest

from tiny_nqs.sr import cholesky, pinv_smooth, sr_update


def random_inputs(n_samples=12, n_params=7):
    k1, k2, k3, k4 = jax.random.split(jax.random.key(2), 4)
    O = jax.random.normal(k1, (n_samples, n_params)) + 1j * jax.random.normal(
        k2, (n_samples, n_params)
    )
    E = jax.random.normal(k3, (n_samples,)) + 1j * jax.random.normal(k4, (n_samples,))
    return O, E


@pytest.mark.parametrize("solver", ["cholesky", "pinv_smooth"])
def test_sample_space_and_parameter_space_updates_agree(solver):
    O, E = random_inputs()
    ntk = sr_update(O, E, mode="ntk", solver=solver, diag_shift=1e-3)
    sr = sr_update(O, E, mode="sr", solver=solver, diag_shift=1e-3)
    assert ntk.shape == (O.shape[1],)
    assert jnp.allclose(ntk, sr, rtol=1e-8)


def test_update_is_the_regularized_natural_gradient():
    O, E = random_inputs()
    dO = O - jnp.mean(O, axis=0)
    S = (dO.conj().T @ dO).real / O.shape[0]
    F = (dO.conj().T @ (E - jnp.mean(E))).real / O.shape[0]
    expected = jnp.linalg.solve(S + 1e-3 * jnp.eye(O.shape[1]), F)
    assert jnp.allclose(sr_update(O, E, mode="sr", diag_shift=1e-3), expected)


def test_unknown_mode_is_rejected():
    O, E = random_inputs()
    with pytest.raises(ValueError, match="mode"):
        sr_update(O, E, mode="minsr")


def test_solvers_agree_on_a_well_conditioned_matrix():
    M = jax.random.normal(jax.random.key(3), (6, 6))
    A = M @ M.T + jnp.eye(6)
    b = jnp.arange(6.0)
    assert jnp.allclose(pinv_smooth(A, b), cholesky(A, b))
    assert jnp.allclose(A @ cholesky(A, b), b)


def test_pinv_smooth_survives_a_singular_matrix():
    v = jnp.array([1.0, 2.0, 3.0])
    A = jnp.outer(v, v)  # rank 1
    x = pinv_smooth(A, v)
    assert jnp.all(jnp.isfinite(x))
    assert jnp.allclose(A @ x, v)
    assert not jnp.all(jnp.isfinite(cholesky(A, v)))


def test_unknown_solver_is_rejected():
    O, E = random_inputs()
    with pytest.raises(ValueError, match="solver must be 'cholesky' or 'pinv_smooth'"):
        sr_update(O, E, solver="lu")
