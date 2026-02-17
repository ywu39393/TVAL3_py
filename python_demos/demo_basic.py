"""Python demo matching MATLAB demo.m (real phantom + random matrix)."""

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

    A = rng.random((m, p * q)) - 0.5
    I = synthetic_phantom(n)

    b = A @ I.reshape(-1, order="F")

    opts = {
        "mu": 2**8,
        "beta": 2**5,
        "tol": 1e-3,
        "maxit": 300,
        "TVnorm": 1,
        "nonneg": True,
    }

    t0 = time.perf_counter()
    U, out = tval3(A, b, p, q, opts)
    elapsed = time.perf_counter() - t0

    err = rel_err(U, I)
    print(f"[demo_basic] measurements={ratio*100:.1f}% rel_err={err*100:.3f}% time={elapsed:.2f}s")
    print(f"[demo_basic] iterations={int(out['itr'][0])}")

    maybe_plot_image_pair(
        I,
        np.real(U),
        "Original phantom",
        "Recovered by TVAL3",
        footer=f"{ratio*100:.1f}% measurements | rel err {err*100:.3f}% | {elapsed:.2f}s",
        plot=plot,
    )


if __name__ == "__main__":
    main()
