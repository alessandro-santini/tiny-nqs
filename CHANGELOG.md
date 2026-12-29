# Changelog

## 0.1.0 - 2026-12-28

### Added

- `ViT` and `RBM` wave functions with complex output and real parameters.
- `ViT((Lx, Ly), ...)` cuts a square lattice into square patches.
- Metropolis sampling on parallel chains, with single-spin flips or exchanges of
  the two spins of a bond (`exchange=bonds`), which conserve the magnetization.
- `spin_model`: the local energy of two-body spin models (XX, YY and ZZ couplings,
  X and Z fields) on any set of bonds, with `chain` and `square` lattices, and
  the `<Z_i Z_j>` and `<X>` estimators.
- Stochastic reconfiguration in parameter space (`mode="sr"`) and in sample space
  (`mode="ntk"`), with `cholesky` and `pinv_smooth` solvers. An unknown mode or
  solver raises `ValueError`.
- `run` takes a number or a schedule for `diag_shift`; the example script and the
  notebook decay it exponentially from 1e-4 to 1e-7.
- `run` raises `FloatingPointError` when the energy or the parameters stop being
  finite.
- `measure` reports the standard error over the independent chains. With
  exchange moves its `<X>` is 0.
- `run` and `measure`, and an example script and notebook that compare with the
  exact free-fermion solution from `freefermions`.
