# TVAL3 Python Package

Standalone Python package for the TVAL3 algorithm (ported from MATLAB TVAL3 v1.0).

## What is included

- `tval3/` core package
- `tval3_python.py` compatibility shim
- `python_demos/` runnable demo scripts
- `python_demos/assets/barbara256.tif` demo asset

## Install

```bash
python3 -m pip install -e .
```

Optional demo plotting/image dependencies:

```bash
python3 -m pip install -e ".[demo]"
```

## Quick usage

```python
import numpy as np
from tval3 import tval3

n = 64
p = q = n
m = int(0.3 * n * n)
A = np.random.randn(m, p * q)
x_true = np.zeros((n, n))
x_true[16:48, 16:48] = 1.0
b = A @ x_true.reshape(-1, order="F")

opts = {
    "mu": 2**8,
    "beta": 2**5,
    "TVnorm": 1,
    "nonneg": True,
}

U, out = tval3(A, b, p, q, opts)
```

## Demos

Run from repo root:

```bash
python3 python_demos/demo_basic.py
python3 python_demos/demo_phantom.py
python3 python_demos/demo_complex.py
python3 python_demos/demo_dft.py
python3 python_demos/demo_barbara_wh.py
```

Add `--plot` to visualize.

## Notes

- MATLAB `picks` are 1-based; Python uses 0-based indexing.
- Reshape/flatten uses column-major order (`order="F"`) to match MATLAB.
