# tiny-nqs

A minimal neural quantum state in JAX. It finds ground states of two-body spin
models with variational Monte Carlo. The example is the transverse-field Ising
chain, checked against the exact free-fermion solution from
[freefermions](https://github.com/alessandro-santini/freefermions).

- **Hamiltonians**: two-body spin models on any lattice; chains and square
  lattices are built in.
- **Wave functions**: a vision transformer with a complex log-cosh output layer,
  and a complex RBM.
- **Sampling**: Metropolis on parallel chains, flipping single spins or exchanging
  the two spins of a bond.
- **Optimization**: stochastic reconfiguration, solved in parameter space or in
  sample space (the neural tangent kernel), with a Cholesky or a smoothed
  pseudo-inverse solver.

tiny-nqs is meant for learning how neural quantum states work, not as
state-of-the-art code: for research, use [NetKet](https://github.com/netket/netket).

## Quick start

Python 3.12 or newer.

```bash
uv sync
```

```python
import jax
from tiny_nqs import ViT, chain, measure, run, spin_model

L, J, h = 8, 1.0, 1.0
k_model, k_run, k_measure = jax.random.split(jax.random.key(0), 3)

ising = spin_model(chain(L), Jz=-J, hx=-h)  # H = -J sum ZZ - h sum X
model = ViT(L, key=k_model)  # or RBM(L, key=k_model)
model, sigmas, history = run(model, ising, k_run, L=L, n_chains=512, n_steps=300)

result = measure(model, ising, sigmas, k_measure)
print(result["energy"] / L)  # also "error", "zz" (L x L) and "x"
```

## Wave functions

Both map a configuration σ to the complex number log ψ(σ).

`RBM(L, key=key, alpha=2)`

```
 σ : L spins ±1
  │
  ├───────────── a · σ ────────────────────────┐
  │                                            ├──→ log ψ(σ)
  └── W σ + b ──→ log cosh ──→ sum over the ───┘
      α L hidden units         hidden units

 a, b and W are complex
```

`ViT(L, key=key)` for a chain, `ViT((Lx, Ly), key=key)` for a square lattice
stored row by row

```
 σ : spins ±1
  │   cut into patches: b spins of a chain, or b × b blocks of a lattice
  ▼
 Linear + positional embedding ──→ x : one vector of size d per patch
  │
  ▼
 encoder block, n_layers times
     x ← x + g₁ ⊙ Attention(LayerNorm(x))
     x ← x + g₂ ⊙ MLP(LayerNorm(x))
     g₁ = g₂ = 0 at the start: the block is the identity until it is opened
  │
  ▼
 sum over patches ──→ LayerNorm ──→ z
  │
  ├── Linear ──→ LayerNorm ──→ u
  └── Linear ──→ LayerNorm ──→ v
  │
  ▼
 log ψ(σ) = Σ_α log cosh(u_α + i v_α)
```

## Hamiltonians

`spin_model` builds the local energy of

    H = sum_<ij> (Jx X_i X_j + Jy Y_i Y_j + Jz Z_i Z_j) + sum_i (hx X_i + hz Z_i)

on any set of bonds. `chain(L)` and `square(Lx, Ly)` give the bonds of periodic
lattices; any integer array of pairs works, and each coupling is a number or an
array with one entry per bond or per site.

```python
from tiny_nqs import ViT, chain, run, spin_model, square

ising_chain = spin_model(chain(8), Jz=-1.0, hx=-1.0)  # -J sum ZZ - h sum X

ising_square = spin_model(square(4, 4), Jz=-1.0, hx=-3.0)
model = ViT((4, 4), key=key)
model, sigmas, history = run(model, ising_square, key, L=16)  # L is the number of spins
```

`run` and `measure` take any function `local_energy(model, sigma)`, so a model
outside this family only needs its own local energy.

The sampler flips one spin at a time, which suits models with a transverse field.
A model that conserves the magnetization, such as the Heisenberg model, needs
moves that conserve it too: with `exchange=bonds` the sampler exchanges the two
spins of a random bond, and the chains start from zero magnetization.

```python
bonds = chain(8)
# the Heisenberg antiferromagnet with one sublattice rotated: its ground state is positive
heisenberg = spin_model(bonds, Jx=-1.0, Jy=-1.0, Jz=1.0)
model, sigmas, history = run(model, heisenberg, key, L=8, exchange=bonds)
result = measure(model, heisenberg, sigmas, key, exchange=bonds)
```

Models that conserve only the parity, with different XX and YY couplings and no
X field, are not covered: they need moves that flip two equal spins.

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

## Conventions

- **Configurations** are arrays of +1 and -1 in the Z basis, and `model(sigma)`
  takes one configuration; batches go through `jax.vmap`.
- **The example** is the Ising chain H = - J sum_i Z_i Z_{i+1} - h sum_i X_i with
  periodic boundaries.
- **freefermions** writes the same chain as `XYHamiltonian(L, Jx=J, Jy=0, hz=h, pbc=True)`,
  with X and Z swapped: its XX correlator is our `<Z_i Z_j>` and its Z
  magnetization is our `<X>`.
- **Update**: `mode="ntk"` solves a system of size twice the number of samples,
  `mode="sr"` one of size the number of parameters; use `"sr"` only for small
  models such as the RBM. `solver="cholesky"` is fast and gives NaN when the
  matrix is not positive definite, `solver="pinv_smooth"` is slower and always
  finite. `diag_shift` is a number or a schedule such as
  `optax.exponential_decay(1e-4, n_steps, 1e-3)`, which goes from 1e-4 to 1e-7.
  Start small: with 1e-3 or more at the start the transformer stalls.
- **Precision**: importing `tiny_nqs` switches JAX to float64.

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
