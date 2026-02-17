"""Backward-compatible import shim.

The project has been split into the `tval3/` package.
Prefer:
    from tval3 import tval3, TVAL3Options
"""

from tval3 import TVAL3Options, tval3
from tval3.fourier import fp1d, fp_t1d, fp2d, fp_t2d, getA
from tval3.operators import dive, forward_d
from tval3.utils import is_in_interval, mri_mask
from tval3.walsh import A_fwh, At_fwh, fwhtrans, ifwhtrans

__all__ = [
    "TVAL3Options",
    "tval3",
    "forward_d",
    "dive",
    "fp1d",
    "fp_t1d",
    "fp2d",
    "fp_t2d",
    "getA",
    "fwhtrans",
    "ifwhtrans",
    "A_fwh",
    "At_fwh",
    "is_in_interval",
    "mri_mask",
]
