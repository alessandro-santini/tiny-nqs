"""Ground state of the transverse-field Ising chain, compared with the exact solution.

    uv run python examples/tfim.py                # transformer
    uv run python examples/tfim.py --model rbm

Prints the energy next to the free-fermion value for three fields and writes
the correlations <Z_0 Z_r> to examples/tfim.png.
"""

import argparse
from pathlib import Path

import jax
import matplotlib.pyplot as plt
import numpy as np
import optax
from freefermions import CorrelationFunctions, XYHamiltonian, ground_state_energy_and_parity

from tiny_nqs import RBM, ViT, chain, measure, run, spin_model

J = 1.0


def exact(L, h):
    """Energy, <Z_i Z_j> and <X> from freefermions, whose X is our Z and whose Z is our X."""
    energy, _, parity = ground_state_energy_and_parity(XYHamiltonian, L, J, 0.0, h, pbc=True)
    H = XYHamiltonian(L, J, 0.0, h, pbc=True, parity=parity)
    corr = CorrelationFunctions(H, parity=parity)
    return energy, corr.xx_correlator_matrix().real, np.mean(corr.magnetization_z().real)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", choices=["vit", "rbm"], default="vit")
    parser.add_argument("--L", type=int, default=8)
    parser.add_argument("--n-steps", type=int, default=300)
    parser.add_argument("--n-chains", type=int, default=512)
    args = parser.parse_args()

    _, ax = plt.subplots(figsize=(5, 3.5))
    r = np.arange(args.L)
    print(f"{'h':>4} {'E / L':>11} {'exact':>11} {'rel. error':>11} {'<X>':>8} {'exact':>8}")
    for h, color in zip((0.5, 1.0, 2.0), ("C0", "C1", "C2"), strict=True):
        k_model, k_run, k_measure = jax.random.split(jax.random.key(0), 3)
        model = (ViT if args.model == "vit" else RBM)(args.L, key=k_model)
        local_energy = spin_model(chain(args.L), Jz=-J, hx=-h)  # -J sum ZZ - h sum X
        # the regularization of the SR solve decays from 1e-2 to 1e-7 during the run
        diag_shift = optax.exponential_decay(1e-2, transition_steps=args.n_steps, decay_rate=1e-5)
        model, sigmas, _ = run(
            model, local_energy, k_run, L=args.L,
            n_chains=args.n_chains, n_steps=args.n_steps, diag_shift=diag_shift,
        )  # fmt: skip
        result = measure(model, local_energy, sigmas, k_measure)
        energy, zz, x = exact(args.L, h)
        error = abs(result["energy"] - energy) / abs(energy)
        print(
            f"{h:4.1f} {result['energy'] / args.L:11.6f} {energy / args.L:11.6f} {error:11.1e}"
            f" {result['x']:8.4f} {x:8.4f}"
        )
        ax.plot(r, zz[0], "-", color=color, label=f"h = {h}")
        ax.plot(r, result["zz"][0], "o", color=color)

    ax.set(xlabel="r", ylabel=r"$\langle Z_0 Z_r \rangle$", title=f"{args.model}, L = {args.L}")
    ax.legend(title="line: exact, dots: VMC", loc="center left", bbox_to_anchor=(1.0, 0.5))
    path = Path(__file__).with_name("tfim.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
