"""Python demo matching Demos/demo_phantom.m (complex matrix + continuation)."""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from common import maybe_plot_image_pair, parse_common_args, rel_err, synthetic_phantom
from tval3 import tval3


def main() -> None:
    plot, seed = parse_common_args()
    rng = np.random.default_rng(seed)

    n = 64
    ratio = 0.3
    p = q = n
    m = int(round(ratio * n * n))

    A = (rng.random((m, p * q)) - 0.5) + 1j * (rng.random((m, p * q)) - 0.5)
    I = synthetic_phantom(n)

    sigma = 0.0
    f = A @ I.reshape(-1, order="F")
    favg = np.mean(np.abs(f))
    f = f + sigma * favg * (rng.standard_normal(m) + 1j * rng.standard_normal(m))

    opts = {
        "mu": 2**13,
        "beta": 2**9,
        "mu0": 2**4,
        "beta0": 2**0,
        "tol_inn": 1e-4,
        "tol": 1e-5,
        "maxit": 300,
        "TVnorm": 1,
        "nonneg": True,
        "Ut": I,
    }

    t0 = time.perf_counter()
    U, out = tval3(A, f, p, q, opts)
    elapsed = time.perf_counter() - t0

    err = rel_err(U, I)
    print(f"[demo_phantom] measurements={ratio*100:.1f}% rel_err={err*100:.3f}% time={elapsed:.2f}s")
    print(f"[demo_phantom] iterations={int(out['itr'][0])}")

    maybe_plot_image_pair(
        I,
        np.real(U),
        "Original phantom",
        "Recovered by TVAL3",
        footer=f"complex A | rel err {err*100:.3f}% | {elapsed:.2f}s",
        plot=plot,
    )


if __name__ == "__main__":
    main()
