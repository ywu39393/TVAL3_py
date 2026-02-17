"""Python demo matching Demos/demo_barbara.m (permuted Walsh-Hadamard)."""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from common import load_barbara, maybe_plot_image_pair, parse_common_args, rel_err
from tval3 import tval3
from tval3.walsh import A_fwh, At_fwh


def main() -> None:
    plot, seed = parse_common_args()
    rng = np.random.default_rng(seed)

    ratio = 0.6
    sidelength = 256
    N = sidelength**2
    M = int(round(ratio * N))

    image_path = ROOT / "python_demos" / "assets" / "barbara256.tif"
    try:
        Im = load_barbara(image_path)
    except RuntimeError as exc:
        print(f"[demo_barbara_wh] warning: {exc}")
        print("[demo_barbara_wh] using synthetic fallback image instead.")
        yy, xx = np.mgrid[-1:1:complex(0, sidelength), -1:1:complex(0, sidelength)]
        Im = ((xx**2 + yy**2) < 0.55**2).astype(float)
        Im += 0.25 * (((xx + 0.25) ** 2 + (yy - 0.2) ** 2) < 0.15**2)

    p = rng.permutation(N)
    picks = p[:M].copy()
    # MATLAB script avoids the first transform coefficient.
    mask0 = np.where(picks == 0)[0]
    if mask0.size > 0:
        picks[mask0[0]] = p[M]

    perm = rng.permutation(N)

    def A(x: np.ndarray, mode: int) -> np.ndarray:
        if mode == 1:
            return A_fwh(x, picks, perm)
        if mode == 2:
            return At_fwh(x, picks, perm)
        raise ValueError("mode must be 1 or 2")

    b = A(Im.reshape(-1, order="F"), 1)
    sigma = 0.04
    b = b + sigma * np.mean(np.abs(b)) * rng.standard_normal(M)

    opts = {
        "mu": 2**12,
        "beta": 2**6,
        "mu0": 2**4,
        "beta0": 2**-2,
        "maxcnt": 10,
        "tol_inn": 1e-3,
        "tol": 1e-6,
        "maxit": 300,
    }

    t0 = time.perf_counter()
    estIm, out = tval3(A, b, sidelength, sidelength, opts)
    elapsed = time.perf_counter() - t0

    estIm = estIm - np.min(estIm)
    err = rel_err(estIm, Im)
    print(f"[demo_barbara_wh] measurements={ratio*100:.1f}% rel_err={err*100:.3f}% time={elapsed:.2f}s")
    print(f"[demo_barbara_wh] iterations={int(out['itr'][0])}")

    maybe_plot_image_pair(
        Im,
        estIm,
        f"Original Barbara {sidelength}x{sidelength}",
        f"Recovered Barbara ({ratio*100:.0f}% measurements)",
        footer=f"noise={sigma*100:.1f}% | rel err {err*100:.3f}% | {elapsed:.2f}s",
        plot=plot,
    )


if __name__ == "__main__":
    main()
