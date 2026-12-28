# Changelog

## 0.1.0 - 2026-12-28

### Added

- `ViT` and `RBM` wave functions with complex output and real parameters.
- `ViT((Lx, Ly), ...)` cuts a square lattice into square patches.
- Single-spin-flip Metropolis sampling on parallel chains.
- Local energy, `<Z_i Z_j>` and `<X>` of the periodic transverse-field Ising chain.
- Stochastic reconfiguration in parameter space (`mode="sr"`) and in sample space
  (`mode="ntk"`), with `cholesky` and `pinv_smooth` solvers.
- `run` takes a number or a schedule for `diag_shift`; the example script decays
  it exponentially from 1e-2 to 1e-7.
- `run` and `measure`, and an example script and notebook that compare with the
  exact free-fermion solution from `freefermions`.
