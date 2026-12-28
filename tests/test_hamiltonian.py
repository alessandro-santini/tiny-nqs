import jax
import jax.numpy as jnp
import numpy as np
import pytest
from exact import configurations, spin_matrix
from helpers import open_gates

from tiny_nqs.hamiltonian import chain, spin_model, square, x_magnetization, zz_correlations
from tiny_nqs.model import RBM, ViT

KEY = jax.random.key(1)

# (number of sites, bonds, couplings, wave functions)
CASES = {
    "ising chain": (6, chain(6), {"Jz": -1.0, "hx": -0.7}, ["rbm", "vit"]),
    "xyz chain in a field": (
        6,
        chain(6),
        {"Jx": 0.7, "Jy": -0.4, "Jz": 1.1, "hx": 0.3, "hz": -0.2},
        ["rbm", "vit"],
    ),
    "ising square lattice": (9, square(3, 3), {"Jz": -1.0, "hx": -3.0}, ["rbm", "vit 2d"]),
    "couplings that depend on the bond and on the site": (
        6,
        chain(6),
        {"Jx": jnp.linspace(0.2, 1.2, 6), "Jz": jnp.linspace(-1.0, 1.0, 6), "hx": jnp.arange(6.0)},
        ["rbm"],
    ),
}


def make(name, L):
    if name == "rbm":
        return RBM(L, key=KEY, scale=0.3)
    if name == "vit":
        return open_gates(ViT(L, key=KEY))
    return open_gates(ViT((3, 3), key=KEY, patch_size=1))


@pytest.mark.parametrize(
    "case, name", [(case, name) for case, values in CASES.items() for name in values[3]]
)
def test_local_energy_is_H_psi_over_psi(case, name):
    L, bonds, couplings, _ = CASES[case]
    model = make(name, L)
    sigma = jnp.asarray(configurations(L))
    psi = np.exp(np.asarray(jax.vmap(model)(sigma)))
    local_energy = spin_model(bonds, **couplings)
    e_loc = jax.vmap(lambda s: local_energy(model, s))(sigma)
    expected = spin_matrix(L, bonds, **couplings) @ psi / psi
    np.testing.assert_allclose(e_loc, expected, rtol=1e-9, atol=1e-9)


def test_chain_bonds():
    assert jnp.array_equal(chain(4), jnp.array([[0, 1], [1, 2], [2, 3], [3, 0]]))


def test_square_lattice_bonds():
    # the 3 x 3 lattice, stored row by row:  0 1 2 / 3 4 5 / 6 7 8
    bonds = {tuple(sorted(bond)) for bond in np.asarray(square(3, 3)).tolist()}
    assert len(bonds) == 18
    assert {(0, 1), (0, 2), (0, 3), (0, 6), (4, 5), (4, 7), (2, 8), (6, 8)} <= bonds
    assert all(sum(site in bond for bond in bonds) == 4 for site in range(9))


def test_x_magnetization_on_all_configurations():
    # With every configuration given once, the estimator is the plain average of
    # psi(flipped) / psi, which is computed here from the full vector.
    L = 6
    model = make("rbm", L)
    sigma = jnp.asarray(configurations(L))
    psi = np.exp(np.asarray(jax.vmap(model)(sigma)))
    n = np.arange(2**L)
    expected = np.mean([psi[n ^ (1 << i)] / psi for i in range(L)]).real
    assert x_magnetization(model, sigma) == pytest.approx(expected, rel=1e-10)


def test_zz_correlations_of_two_known_samples():
    sigmas = jnp.array([[1.0, 1.0, -1.0], [1.0, -1.0, -1.0]])
    expected = jnp.array([[1.0, 0.0, -1.0], [0.0, 1.0, 0.0], [-1.0, 0.0, 1.0]])
    assert jnp.allclose(zz_correlations(sigmas), expected)
