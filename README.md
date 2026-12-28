# tiny-nqs

A minimal neural quantum state in JAX. It finds the ground state of the
transverse-field Ising chain with variational Monte Carlo and checks it against
the exact free-fermion solution from
[freefermions](https://github.com/alessandro-santini/freefermions).

- **Wave functions**: a vision transformer with a complex log-cosh output layer,
  and a complex RBM.
- **Sampling**: single-spin-flip Metropolis on parallel chains.
- **Optimization**: stochastic reconfiguration, solved in parameter space or in
  sample space (the neural tangent kernel), with a Cholesky or a smoothed
  pseudo-inverse solver.

## Purpose

tiny-nqs is written to be read. It shows how a neural quantum state works from
end to end: the wave function, the sampler, the local energy and the
optimization step each fit in one short file in `src/tiny_nqs`, and every piece
is tested against an exact result.

It is a teaching code, not a state-of-the-art one. It covers a single
Hamiltonian, imposes no symmetries and makes no attempt at performance. For
research, use [NetKet](https://github.com/netket/netket), the established library
for neural quantum states, which provides many more models, samplers and
optimizers and runs at scale.

## Quick start

Python 3.12 or newer.

```bash
uv sync
```

```python
import jax
from tiny_nqs import ViT, measure, run

L, J, h = 8, 1.0, 1.0
k_model, k_run, k_measure = jax.random.split(jax.random.key(0), 3)

model = ViT(L, key=k_model)  # or RBM(L, key=k_model)
model, sigmas, history = run(model, k_run, L=L, J=J, h=h, n_chains=512, n_steps=300)

result = measure(model, sigmas, k_measure, J=J, h=h)
print(result["energy"] / L)  # also "error", "zz" (L x L) and "x"
```

## Conventions

- **Hamiltonian**: H = - J sum_i Z_i Z_{i+1} - h sum_i X_i with periodic
  boundaries. Configurations are arrays of +1 and -1 in the Z basis.
- **Wave function**: `model(sigma)` returns the complex number log psi(sigma) for
  one configuration; batches go through `jax.vmap`.
- **freefermions** writes the same chain as `XYHamiltonian(L, Jx=J, Jy=0, hz=h, pbc=True)`,
  with X and Z swapped: its XX correlator is our `<Z_i Z_j>` and its Z
  magnetization is our `<X>`.
- **Update**: `run(..., mode="ntk")` solves a system of size twice the number of
  samples, `mode="sr"` one of size the number of parameters. They give the same
  step; use `"sr"` only for small models such as the RBM.
- **Solver**: `solver="cholesky"` is fast and gives NaN when the matrix is not
  positive definite; `solver="pinv_smooth"` is slower and always finite.
- **Precision**: importing `tiny_nqs` switches JAX to float64.

## Example

```bash
uv run python examples/tfim.py               # transformer
uv run python examples/tfim.py --model rbm
```

It prints the energy next to the exact value at h = 0.5, 1 and 2, and writes the
correlations to `examples/tfim.png`.

`examples/tfim.ipynb` is a notebook that follows one optimization at the critical
point step by step: the convergence of the energy, the correlations, and the
two forms of the update. To run it again:

```bash
uv sync --group examples
uv run jupyter nbconvert --to notebook --execute --inplace examples/tfim.ipynb
```

## Development

```bash
uv sync                     # library, test and lint tools
uv run pre-commit install   # once: lint and format on every commit
uv run pytest
uv run ruff check && uv run ruff format --check
```

The tests compare with brute-force sums over all configurations of small chains
and with freefermions.

To release: `uv version --bump minor` (or `patch`), add an entry to
`CHANGELOG.md`, commit, then `git tag vX.Y.Z && git push --tags`. CI fails when
the changelog has no entry for the current version.

## License

MIT, see [LICENSE](LICENSE).
