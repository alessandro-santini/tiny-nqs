"""Stochastic reconfiguration, in parameter space and in sample space.

With O[s, k] = d log psi(sigma_s) / d theta_k and local energies E[s], let
dO = (O - mean O) / sqrt(N_s) and dE = (E - mean E) / sqrt(N_s), and stack real
and imaginary parts:

    X = [Re dO; Im dO]   shape (2 N_s, P)
    f = [Re dE; Im dE]   shape (2 N_s,)

The quantum geometric tensor is S = X^T X and half the energy gradient is X^T f.
The SR direction (S + lambda)^-1 X^T f can be computed in two ways:

    mode="sr":   solve the P x P system       (X^T X + lambda) dtheta = X^T f
    mode="ntk":  solve the 2N_s x 2N_s system (X X^T + lambda) y = f, dtheta = X^T y

X X^T is the neural tangent kernel on the samples. The two results are equal;
pick the mode with the smaller matrix.
"""

import jax.numpy as jnp
import jax.scipy.linalg


def cholesky(A, b):
    """Solve A x = b for symmetric positive definite A. Returns NaN when A is not."""
    return jax.scipy.linalg.cho_solve(jax.scipy.linalg.cho_factor(A), b)


def pinv_smooth(A, b, rtol=1e-12):
    """Solve A x = b for symmetric A with a smoothly regularized pseudo-inverse.

    Each inverse eigenvalue 1 / e is multiplied by 1 / (1 + (rtol * e_max / e)^6),
    which is 1 for e >> rtol * e_max and suppresses the smaller eigenvalues.
    """
    e, U = jnp.linalg.eigh(A)
    inverse = e**5 / (e**6 + (rtol * e[-1]) ** 6)  # the same expression, finite at e = 0
    return U @ (inverse * (U.T @ b))


SOLVERS = {"cholesky": cholesky, "pinv_smooth": pinv_smooth}


def sr_update(O, E, *, mode="ntk", solver="cholesky", diag_shift=1e-4):
    """SR direction dtheta, shape (P,), from O (N_s, P) and E (N_s,), both complex.

    The parameters are updated as theta <- theta - learning_rate * dtheta.
    """
    if solver not in SOLVERS:
        names = " or ".join(repr(name) for name in SOLVERS)
        raise ValueError(f"solver must be {names}, got {solver!r}")
    n_samples, n_params = O.shape
    dO = (O - jnp.mean(O, axis=0)) / jnp.sqrt(n_samples)
    dE = (E - jnp.mean(E)) / jnp.sqrt(n_samples)
    X = jnp.concatenate([dO.real, dO.imag])
    f = jnp.concatenate([dE.real, dE.imag])
    solve = SOLVERS[solver]
    if mode == "ntk":
        return X.T @ solve(X @ X.T + diag_shift * jnp.eye(2 * n_samples), f)
    if mode == "sr":
        return solve(X.T @ X + diag_shift * jnp.eye(n_params), X.T @ f)
    raise ValueError(f"mode must be 'ntk' or 'sr', got {mode!r}")
