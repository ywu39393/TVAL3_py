"""Shared demo helpers."""

from __future__ import annotations

from pathlib import Path
from typing import Tuple

import numpy as np


def rel_err(x: np.ndarray, y: np.ndarray) -> float:
    den = max(float(np.linalg.norm(y)), np.finfo(float).eps)
    return float(np.linalg.norm(x - y) / den)


def synthetic_phantom(n: int) -> np.ndarray:
    """Create a Shepp-Logan-like phantom without mandatory extra deps."""
    try:
        from skimage.data import shepp_logan_phantom
        from skimage.transform import resize

        img = shepp_logan_phantom()
        img = resize(img, (n, n), order=1, anti_aliasing=True, preserve_range=True)
        return np.asarray(img, dtype=float)
    except Exception:
        pass

    yy, xx = np.mgrid[-1:1:complex(0, n), -1:1:complex(0, n)]
    img = np.zeros((n, n), dtype=float)
    ellipses = [
        (0.69, 0.92, 0.0, 0.0, 0.0, 1.0),
        (0.6624, 0.874, 0.0, -0.0184, 0.0, -0.8),
        (0.11, 0.31, 0.22, 0.0, -18.0, -0.2),
        (0.16, 0.41, -0.22, 0.0, 18.0, -0.2),
        (0.21, 0.25, 0.0, 0.35, 0.0, 0.1),
    ]
    for a, b, x0, y0, theta, v in ellipses:
        t = np.deg2rad(theta)
        ct, st = np.cos(t), np.sin(t)
        x = xx - x0
        y = yy - y0
        expr = ((x * ct + y * st) / a) ** 2 + ((y * ct - x * st) / b) ** 2
        img[expr <= 1.0] += v
    img -= img.min()
    img /= max(img.max(), np.finfo(float).eps)
    return img


def load_barbara(path: Path) -> np.ndarray:
    """Load Barbara image from Utilities/barbara256.tif."""
    try:
        from PIL import Image

        arr = np.asarray(Image.open(path))
    except Exception:
        try:
            import matplotlib.image as mpimg

            arr = mpimg.imread(path)
            if arr.dtype != np.uint8 and arr.max() <= 1.0:
                arr = (arr * 255.0).astype(np.uint8)
        except Exception as exc:
            raise RuntimeError(
                "Unable to load barbara256.tif. Install Pillow or matplotlib."
            ) from exc

    if arr.ndim == 3:
        return arr[..., 2].astype(float)
    return arr.astype(float)


def maybe_plot_image_pair(
    original: np.ndarray,
    recovered: np.ndarray,
    title_left: str,
    title_right: str,
    footer: str = "",
    plot: bool = False,
) -> None:
    if not plot:
        return
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(11, 5))
    axes[0].imshow(original, cmap="gray")
    axes[0].set_title(title_left)
    axes[0].axis("off")
    axes[1].imshow(recovered, cmap="gray")
    axes[1].set_title(title_right)
    axes[1].axis("off")
    if footer:
        fig.text(0.5, 0.02, footer, ha="center")
    plt.tight_layout()
    plt.show()


def maybe_plot_signal_pair(
    x_true: np.ndarray,
    x_rec: np.ndarray,
    title: str,
    plot: bool = False,
) -> None:
    if not plot:
        return
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 1, figsize=(11, 6), sharex=True)
    axes[0].plot(np.real(x_true), "r.", label="true")
    axes[0].plot(np.real(x_rec), "b-", label="recovered")
    axes[0].set_title(f"{title} (real)")
    axes[0].legend()
    axes[1].plot(np.imag(x_true), "r.", label="true")
    axes[1].plot(np.imag(x_rec), "b-", label="recovered")
    axes[1].set_title(f"{title} (imag)")
    axes[1].legend()
    plt.tight_layout()
    plt.show()


def parse_common_args() -> Tuple[bool, int]:
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--plot", action="store_true", help="Show matplotlib figures.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    args = parser.parse_args()
    return bool(args.plot), int(args.seed)
