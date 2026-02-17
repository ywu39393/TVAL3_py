"""Python demo matching Demos/demo_DFT.m (partial DFT operator)."""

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


def pdft_times(x: np.ndarray, picks: np.ndarray, perm: np.ndarray) -> np.ndarray:
    x = np.asarray(x).reshape(-1, order="F")
    n = len(x)
    tx = np.fft.fft(x[perm]) / np.sqrt(n)
    return tx[picks]


def pdft_trans(y: np.ndarray, picks: np.ndarray, perm: np.ndarray) -> np.ndarray:
    y = np.asarray(y).reshape(-1, order="F")
    n = len(perm)
    tx = np.zeros(n, dtype=complex)
    tx[picks] = y
    x = np.zeros(n, dtype=complex)
    x[perm] = np.fft.ifft(tx) * np.sqrt(n)
    return x


def main() -> None:
    plot, seed = parse_common_args()
    rng = np.random.default_rng(seed)

    n = 2**12
    m = int(np.floor(0.25 * n))
    k = int(np.floor(0.01 * m))
    print(f"[demo_dft] size n={n} m={m} k={k}")

    z = np.zeros(n - 1, dtype=complex)
    pz = rng.permutation(n - 1)[:k]
    z[pz] = rng.standard_normal(k) + 1j * rng.standard_normal(k)
    xs = np.cumsum(np.r_[rng.standard_normal(1), z])

    picks = np.sort(rng.permutation(n)[:m])
    picks[0] = 0
    perm = rng.permutation(n)

    def A(x: np.ndarray, mode: int) -> np.ndarray:
        if mode == 1:
            return pdft_times(x, picks, perm)
        if mode == 2:
            return pdft_trans(x, picks, perm)
        raise ValueError("mode must be 1 or 2")

    b = A(xs, 1)
    sigma = 0.05
    b = b + sigma * np.mean(np.abs(b)) * (rng.standard_normal(m) + 1j * rng.standard_normal(m))

    opts = {
        "maxit": 600,
        "mu": 2**4,
        "beta": 2**6,
        "tol": 1e-4,
        "TVnorm": 1,
        "TVL2": True,
    }

    t0 = time.perf_counter()
    x, out = tval3(A, b, n, 1, opts)
    elapsed = time.perf_counter() - t0

    xr = x.reshape(-1, order="F")
    err = rel_err(xr, xs)
    print(f"[demo_dft] rel_err={err*100:.3f}% time={elapsed:.2f}s")
    print(f"[demo_dft] iterations={int(out['itr'][0])}")

    maybe_plot_signal_pair(xs, xr, "Partial DFT recovery", plot=plot)


if __name__ == "__main__":
    main()
