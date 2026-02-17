"""Python demo matching Demos/demo_complex.m (1D complex staircase)."""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from common import maybe_plot_signal_pair, parse_common_args, rel_err
from tval3 import tval3


def main() -> None:
    plot, seed = parse_common_args()
    rng = np.random.default_rng(seed)

    n = 1000
    m = int(np.floor(0.2 * n))
    k = int(np.floor(m / 10))

    A = (rng.random((m, n)) - 0.5) + 1j * (rng.random((m, n)) - 0.5)

    xs = np.zeros(n, dtype=complex)
    p = np.sort(rng.permutation(n)[: max(k - 1, 1)])
    p = np.r_[0, p, n - 1]
    for i in range(len(p) - 1):
        xs[p[i] : p[i + 1] + 1] = rng.random() + 1j * rng.random()

    f = A @ xs
    sigma = 0.02
    f = f + sigma * np.mean(np.abs(f)) * rng.standard_normal(m)

    opts = {
        "mu": 2**5,
        "beta": 2**5,
        "mu0": 2**1,
        "beta0": 2**1,
        "tol": 1e-4,
        "maxit": 600,
        "TVnorm": 1,
    }

    t0 = time.perf_counter()
    x, out = tval3(A, f, n, 1, opts)
    elapsed = time.perf_counter() - t0

    xr = x.reshape(-1, order="F")
    err = rel_err(xr, xs)
    print(f"[demo_complex] m/n={m/n:.3f} rel_err={err*100:.3f}% time={elapsed:.2f}s")
    print(f"[demo_complex] iterations={int(out['itr'][0])}")

    maybe_plot_signal_pair(xs, xr, "Complex staircase recovery", plot=plot)


if __name__ == "__main__":
    main()
