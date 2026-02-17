"""Python reconstruction of the MATLAB TVAL3 v1.0 solver.

This module ports the core algorithm from:
    - Solver/TVAL3.m
    - Solver/ftvcs_alp.m
    - Solver/ftvcs_al_TVL2p.m
and related utility operators in Utilities/*.m.

The main entry point mirrors MATLAB:
    U, out = tval3(A, b, p, q, opts)

`A` can be:
1) a NumPy matrix/ndarray with shape (m, p*q), or
2) a callable with signature A(x, mode):
   - mode == 1: returns A @ x
   - mode == 2: returns A' @ x (adjoint)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Dict, Optional, Tuple, Union

import numpy as np


Array = np.ndarray
LinearOp = Callable[[Array, int], Array]


@dataclass
class TVAL3Options:
    """Solver options mirroring ftvcs_al_opts.m defaults."""

    mu: float = 2**8
    beta: float = 2**5
    tol: float = 1e-6
    tol_inn: float = 1e-3
    maxcnt: int = 10
    maxit: int = 1025
    init: Union[int, Array] = 1
    disp: bool = False
    scale_A: bool = True
    scale_b: bool = True
    consist_mu: bool = False
    mu0: Optional[float] = None
    beta0: Optional[float] = None
    rate_ctn: float = 2.0
    c: float = 1e-5
    gamma: float = 0.6
    gam: float = 0.9995
    rate_gam: float = 0.9
    TVnorm: int = 2
    nonneg: bool = False
    isreal: bool = False
    TVL2: bool = False
    tau: float = 1.8  # Kept for parity with MATLAB options.
    Ut: Optional[Array] = None

    def __post_init__(self) -> None:
        if self.mu <= 0:
            raise ValueError("opts.mu must be positive.")
        if self.beta <= 0:
            raise ValueError("opts.beta must be positive.")
        if self.tol <= 0:
            raise ValueError("opts.tol should be positive.")
        if self.tol_inn <= 0:
            raise ValueError("opts.tol_inn should be positive.")
        if self.maxcnt <= 0:
            raise ValueError("opts.maxcnt should be positive.")
        if self.maxit <= 0:
            raise ValueError("opts.maxit should be positive.")
        if self.rate_ctn <= 1:
            raise ValueError("opts.rate_ctn should be > 1.")
        if not (0 < self.c <= 1):
            raise ValueError("opts.c should be in (0,1].")
        if not (0 < self.gamma <= 1):
            raise ValueError("opts.gamma should be in (0,1].")
        if not (0 < self.gam <= 1):
            raise ValueError("opts.gam should be in (0,1].")
        if not (0 < self.rate_gam <= 1):
            raise ValueError("opts.rate_gam should be in (0,1].")
        if self.TVnorm not in (1, 2):
            raise ValueError("opts.TVnorm should be 1 (anisotropic) or 2 (isotropic).")
        if self.tau <= 0:
            raise ValueError("opts.tau should be positive.")

        if self.mu0 is None:
            self.mu0 = float(self.mu)
        if self.beta0 is None:
            self.beta0 = float(self.beta)
        if self.mu0 <= 0:
            raise ValueError("opts.mu0 should be positive.")
        if self.beta0 <= 0:
            raise ValueError("opts.beta0 should be positive.")


def _merge_opts(opts: Optional[Dict[str, Any]]) -> TVAL3Options:
    if opts is None:
        return TVAL3Options()
    if isinstance(opts, TVAL3Options):
        return opts
    merged = TVAL3Options()
    for key, value in opts.items():
        if not hasattr(merged, key):
            raise ValueError(f"Unknown option: {key}")
        setattr(merged, key, value)
    merged.__post_init__()
    return merged


def _as_col(x: Any) -> Array:
    return np.asarray(x).reshape(-1, order="F")


def _norm(x: Array) -> float:
    return float(np.linalg.norm(x))


def _dotc(x: Array, y: Array) -> complex:
    return np.vdot(x.reshape(-1, order="F"), y.reshape(-1, order="F"))


def _make_operator(A: Union[Array, LinearOp, Any]) -> LinearOp:
    if callable(A):
        def op(x: Array, mode: int) -> Array:
            return _as_col(A(_as_col(x), mode))
        return op

    # Optional support for small operator objects with .times/.trans.
    if hasattr(A, "times") and hasattr(A, "trans"):
        def op(x: Array, mode: int) -> Array:
            if mode == 1:
                return _as_col(A.times(_as_col(x)))
            if mode == 2:
                return _as_col(A.trans(_as_col(x)))
            raise ValueError("mode must be 1 or 2.")
        return op

    mat = np.asarray(A)
    if mat.ndim != 2:
        raise ValueError("Matrix A must be 2D.")

    def op(x: Array, mode: int) -> Array:
        xv = _as_col(x)
        if mode == 1:
            return _as_col(mat @ xv)
        if mode == 2:
            return _as_col(mat.conj().T @ xv)
        raise ValueError("mode must be 1 or 2.")

    return op


def forward_d(U: Array) -> Tuple[Array, Array]:
    """Periodic forward differences in x and y (defDDt.m / ForwardD)."""
    Dux = np.concatenate((np.diff(U, axis=1), U[:, :1] - U[:, -1:]), axis=1)
    Duy = np.concatenate((np.diff(U, axis=0), U[:1, :] - U[-1:, :]), axis=0)
    return Dux, Duy


def dive(X: Array, Y: Array) -> Array:
    """Adjoint divergence operator (defDDt.m / Dive)."""
    DtXY = np.concatenate((X[:, -1:] - X[:, :1], -np.diff(X, axis=1)), axis=1)
    DtXY = DtXY + np.concatenate((Y[-1:, :] - Y[:1, :], -np.diff(Y, axis=0)), axis=0)
    return DtXY.reshape(-1, order="F")


def _tv_shrink(Ux: Array, Uy: Array, beta: float, tv_norm: int) -> Tuple[Array, Array, float]:
    inv_beta = 1.0 / beta
    if tv_norm == 1:
        Wx = np.maximum(np.abs(Ux) - inv_beta, 0.0) * np.sign(Ux)
        Wy = np.maximum(np.abs(Uy) - inv_beta, 0.0) * np.sign(Uy)
        lam1 = float(np.real(np.sum(np.abs(Wx) + np.abs(Wy))))
        return Wx, Wy, lam1

    V = np.sqrt(np.real(Ux * np.conj(Ux) + Uy * np.conj(Uy)))
    V_safe = V.copy()
    V_safe[V_safe == 0] = 1.0
    S = np.maximum(V - inv_beta, 0.0) / V_safe
    Wx = S * Ux
    Wy = S * Uy
    lam1 = float(np.real(np.sum(np.sqrt(np.real(Wx * np.conj(Wx) + Wy * np.conj(Wy))))))
    return Wx, Wy, lam1


def _power_iteration_ata(A: LinearOp, n: int, max_iter: int = 60, tol: float = 5e-2) -> float:
    """Estimate largest eigenvalue of A'*A (ScaleA.m style, but iterative)."""
    rng = np.random.default_rng(0)
    x = rng.standard_normal(n)
    x /= max(_norm(x), np.finfo(float).eps)

    lam_prev = 0.0
    for _ in range(max_iter):
        y = _as_col(A(_as_col(A(x, 1)), 2))
        nrm = _norm(y)
        if nrm <= np.finfo(float).eps:
            return 0.0
        lam = float(np.real(_dotc(x, y)))
        x = y / nrm
        if abs(lam - lam_prev) <= tol * max(1.0, abs(lam)):
            break
        lam_prev = lam

    return max(lam_prev, 0.0)


def scale_A(n: int, mu: float, A: LinearOp, b: Array, option: bool) -> Tuple[float, LinearOp, Array]:
    s2 = _power_iteration_ata(A, n)
    if s2 > 1.0 + 1e-10:
        root = np.sqrt(s2)
        if option:
            mu = mu * s2
        b = _as_col(b) / root

        A_prev = A

        def scaled_A(x: Array, mode: int) -> Array:
            return _as_col(A_prev(_as_col(x), mode)) / root

        return mu, scaled_A, b

    return mu, A, _as_col(b)


def scale_b(mu: float, b: Array, option: bool) -> Tuple[float, Array, float]:
    threshold1 = 0.5
    threshold2 = 1.5
    scl = 1.0
    b = _as_col(b)
    b_dif = float(np.abs(np.max(b) - np.min(b)))
    eps = np.finfo(float).eps

    if b_dif < threshold1 and b_dif > eps:
        scl = threshold1 / b_dif
        b = scl * b
        if option:
            mu = mu / scl
    elif b_dif > threshold2:
        scl = threshold2 / b_dif
        b = scl * b
        if option:
            mu = mu / scl

    return mu, b, scl


def _check_aat_identity(A: LinearOp, m: int) -> bool:
    rng = np.random.default_rng(1)
    tmp = rng.standard_normal(m)
    denom = np.linalg.norm(tmp, ord=1)
    if denom <= np.finfo(float).eps:
        return False
    rel = np.linalg.norm(_as_col(A(_as_col(A(tmp, 2)), 1)) - tmp, ord=1) / denom
    return rel < 1e-3


def _init_u(p: int, q: int, Atb: Array, scl: float, opts: TVAL3Options) -> Tuple[Array, float, float]:
    mu = float(opts.mu0)
    beta = float(opts.beta0)

    init = opts.init
    if np.isscalar(init):
        if int(init) == 0:
            U = np.zeros((p, q), dtype=Atb.dtype)
        elif int(init) == 1:
            U = _as_col(Atb).reshape((p, q), order="F")
        else:
            raise ValueError("opts.init scalar must be 0 or 1.")
    else:
        U0 = np.asarray(init)
        if U0.shape != (p, q):
            U = _as_col(Atb).reshape((p, q), order="F")
        else:
            U = U0 * scl

    return U, mu, beta


def _append_out(out: Dict[str, list], key: str, value: Any) -> None:
    out[key].append(float(np.real(value)))


def _finalize_out(out: Dict[str, list], has_ut: bool) -> Dict[str, Array]:
    final: Dict[str, Array] = {}
    for k, v in out.items():
        if k == "itr":
            final[k] = np.array(v, dtype=int)
        elif k == "n2re" and not has_ut:
            continue
        else:
            final[k] = np.asarray(v)
    return final


def _get_g_tvl2(
    U: Array,
    Ux: Array,
    Uy: Array,
    Wx: Array,
    Wy: Array,
    lam1: float,
    beta: float,
    mu: float,
    A: LinearOp,
    b: Array,
    Atb: Array,
    sigmax: Array,
    sigmay: Array,
) -> Tuple[float, float, float, float, Array, Array, Array]:
    Au = _as_col(A(_as_col(U), 1))
    g = _as_col(A(Au, 2)) - Atb

    Vx = Ux - Wx
    Vy = Uy - Wy
    lam2 = float(np.real(np.sum(Vx * np.conj(Vx) + Vy * np.conj(Vy))))
    g2 = dive(Vx, Vy)

    Aub = Au - b
    lam3 = float(np.real(_dotc(Aub, Aub)))
    lam4 = float(np.real(np.sum(np.conj(sigmax) * Vx + np.conj(sigmay) * Vy)))

    f = float(np.real(lam1 + beta * 0.5 * lam2 + mu * 0.5 * lam3 - lam4))
    return lam2, lam3, lam4, f, g2, Au, g


def _update_g_tvl2(
    p: int,
    q: int,
    lam1: float,
    alpha: float,
    beta: float,
    mu: float,
    Up: Array,
    du: Array,
    gp: Array,
    dg: Array,
    g2p: Array,
    dg2: Array,
    Aup: Array,
    dAu: Array,
    Wx: Array,
    Wy: Array,
    Uxp: Array,
    dUx: Array,
    Uyp: Array,
    dUy: Array,
    b: Array,
    sigmax: Array,
    sigmay: Array,
) -> Tuple[Array, float, float, float, float, Array, Array, Array, Array, Array]:
    g = gp + alpha * dg
    g2 = g2p + alpha * dg2
    U = Up + alpha * du.reshape((p, q), order="F")
    Au = Aup + alpha * dAu
    Ux = Uxp + alpha * dUx
    Uy = Uyp + alpha * dUy

    Vx = Ux - Wx
    Vy = Uy - Wy
    lam2 = float(np.real(np.sum(Vx * np.conj(Vx) + Vy * np.conj(Vy))))
    Aub = Au - b
    lam3 = float(np.real(_dotc(Aub, Aub)))
    lam4 = float(np.real(np.sum(np.conj(sigmax) * Vx + np.conj(sigmay) * Vy)))
    f = float(np.real(lam1 + beta * 0.5 * lam2 + mu * 0.5 * lam3 - lam4))
    return U, lam2, lam3, lam4, f, Ux, Uy, Au, g, g2


def _update_w_tvl2(
    beta: float,
    Wx: Array,
    Wy: Array,
    Ux: Array,
    Uy: Array,
    sigmax: Array,
    sigmay: Array,
    lam1: float,
    lam2: float,
    lam4: float,
    f: float,
    tv_norm: int,
) -> Tuple[float, float, float, float, Array]:
    tmpf = f - lam1 - beta * 0.5 * lam2 + lam4
    if tv_norm == 1:
        lam1 = float(np.real(np.sum(np.abs(Wx) + np.abs(Wy))))
    else:
        lam1 = float(np.real(np.sum(np.sqrt(np.real(Wx * np.conj(Wx) + Wy * np.conj(Wy))))))

    Vx = Ux - Wx
    Vy = Uy - Wy
    g2 = dive(Vx, Vy)
    lam2 = float(np.real(np.sum(Vx * np.conj(Vx) + Vy * np.conj(Vy))))
    lam4 = float(np.real(np.sum(np.conj(sigmax) * Vx + np.conj(sigmay) * Vy)))
    f = float(np.real(tmpf + lam1 + beta * 0.5 * lam2 - lam4))
    return lam1, lam2, lam4, f, g2


def _update_mlp_tvl2(
    beta: float,
    Wx: Array,
    Wy: Array,
    Ux: Array,
    Uy: Array,
    sigmax: Array,
    sigmay: Array,
    lam4: float,
    f: float,
) -> Tuple[Array, Array, float, float]:
    Vx = Ux - Wx
    Vy = Uy - Wy
    sigmax = sigmax - beta * Vx
    sigmay = sigmay - beta * Vy
    tmpf = f + lam4
    lam4 = float(np.real(np.sum(np.conj(sigmax) * Vx + np.conj(sigmay) * Vy)))
    f = float(np.real(tmpf - lam4))
    return sigmax, sigmay, lam4, f


def _get_g_tv(
    U: Array,
    Ux: Array,
    Uy: Array,
    Wx: Array,
    Wy: Array,
    lam1: float,
    beta: float,
    mu: float,
    A: LinearOp,
    b: Array,
    Atb: Array,
    sigmax: Array,
    sigmay: Array,
    delta: Array,
) -> Tuple[float, float, float, float, float, Array, Array, Array]:
    Au = _as_col(A(_as_col(U), 1))
    g = _as_col(A(Au, 2)) - Atb

    Vx = Ux - Wx
    Vy = Uy - Wy
    lam2 = float(np.real(np.sum(Vx * np.conj(Vx) + Vy * np.conj(Vy))))
    g2 = dive(Vx, Vy)

    Aub = Au - b
    lam3 = float(np.real(_dotc(Aub, Aub)))
    lam4 = float(np.real(np.sum(np.conj(sigmax) * Vx + np.conj(sigmay) * Vy)))
    lam5 = float(np.real(_dotc(delta, Aub)))

    f = float(np.real(lam1 + beta * 0.5 * lam2 + mu * 0.5 * lam3 - lam4 - lam5))
    return lam2, lam3, lam4, lam5, f, g2, Au, g


def _update_g_tv(
    p: int,
    q: int,
    lam1: float,
    alpha: float,
    beta: float,
    mu: float,
    Up: Array,
    du: Array,
    gp: Array,
    dg: Array,
    g2p: Array,
    dg2: Array,
    Aup: Array,
    dAu: Array,
    Wx: Array,
    Wy: Array,
    Uxp: Array,
    dUx: Array,
    Uyp: Array,
    dUy: Array,
    b: Array,
    sigmax: Array,
    sigmay: Array,
    delta: Array,
) -> Tuple[Array, float, float, float, float, float, Array, Array, Array, Array, Array]:
    g = gp + alpha * dg
    g2 = g2p + alpha * dg2
    U = Up + alpha * du.reshape((p, q), order="F")
    Au = Aup + alpha * dAu
    Ux = Uxp + alpha * dUx
    Uy = Uyp + alpha * dUy

    Vx = Ux - Wx
    Vy = Uy - Wy
    lam2 = float(np.real(np.sum(Vx * np.conj(Vx) + Vy * np.conj(Vy))))
    Aub = Au - b
    lam3 = float(np.real(_dotc(Aub, Aub)))
    lam4 = float(np.real(np.sum(np.conj(sigmax) * Vx + np.conj(sigmay) * Vy)))
    lam5 = float(np.real(_dotc(delta, Aub)))
    f = float(np.real(lam1 + beta * 0.5 * lam2 + mu * 0.5 * lam3 - lam4 - lam5))
    return U, lam2, lam3, lam4, lam5, f, Ux, Uy, Au, g, g2


def _update_w_tv(
    beta: float,
    Wx: Array,
    Wy: Array,
    Ux: Array,
    Uy: Array,
    sigmax: Array,
    sigmay: Array,
    lam1: float,
    lam2: float,
    lam4: float,
    f: float,
    tv_norm: int,
) -> Tuple[float, float, float, float, Array]:
    tmpf = f - lam1 - beta * 0.5 * lam2 + lam4
    if tv_norm == 1:
        lam1 = float(np.real(np.sum(np.abs(Wx) + np.abs(Wy))))
    else:
        lam1 = float(np.real(np.sum(np.sqrt(np.real(Wx * np.conj(Wx) + Wy * np.conj(Wy))))))

    Vx = Ux - Wx
    Vy = Uy - Wy
    g2 = dive(Vx, Vy)
    lam2 = float(np.real(np.sum(Vx * np.conj(Vx) + Vy * np.conj(Vy))))
    lam4 = float(np.real(np.sum(np.conj(sigmax) * Vx + np.conj(sigmay) * Vy)))
    f = float(np.real(tmpf + lam1 + beta * 0.5 * lam2 - lam4))
    return lam1, lam2, lam4, f, g2


def _update_mlp_tv(
    beta: float,
    mu: float,
    Wx: Array,
    Wy: Array,
    Ux: Array,
    Uy: Array,
    Au: Array,
    b: Array,
    sigmax: Array,
    sigmay: Array,
    delta: Array,
    lam4: float,
    lam5: float,
    f: float,
) -> Tuple[Array, Array, Array, float, float, float]:
    Vx = Ux - Wx
    Vy = Uy - Wy
    sigmax = sigmax - beta * Vx
    sigmay = sigmay - beta * Vy
    Aub = Au - b
    delta = delta - mu * Aub

    tmpf = f + lam4 + lam5
    lam4 = float(np.real(np.sum(np.conj(sigmax) * Vx + np.conj(sigmay) * Vy)))
    lam5 = float(np.real(_dotc(delta, Aub)))
    f = float(np.real(tmpf - lam4 - lam5))
    return sigmax, sigmay, delta, lam4, lam5, f


def _postprocess_u(U: Array, opts: TVAL3Options, scl: float, scaled_b_applied: bool) -> Array:
    if opts.isreal:
        U = np.real(U)
    if scaled_b_applied:
        U = U / scl
    return U


def _ftvcs_al_tvl2(A_in: Union[Array, LinearOp, Any], b_in: Array, p: int, q: int, opts: TVAL3Options) -> Tuple[Array, Dict[str, Array]]:
    n = p * q
    A = _make_operator(A_in)
    b = _as_col(b_in)

    mu = float(opts.mu)
    beta = float(opts.beta)
    tol_inn = float(opts.tol_inn)
    tol_out = float(opts.tol)
    gam = float(opts.gam)

    if _check_aat_identity(A, len(b)):
        opts.scale_A = False

    if opts.scale_A:
        mu, A, b = scale_A(n, mu, A, b, opts.consist_mu)

    scl = 1.0
    scaled_b_applied = False
    if opts.scale_b:
        mu, b, scl = scale_b(mu, b, opts.consist_mu)
        scaled_b_applied = True

    Atb = _as_col(A(b, 2))

    muf = mu
    betaf = beta
    U, mu, beta = _init_u(p, q, Atb, scl, opts)
    if mu > muf:
        mu = muf
    if beta > betaf:
        beta = betaf
    mu_dbeta = mu / beta
    rcdU = U.copy()

    # Use complex accumulators for consistency with complex-valued problems.
    dtype = np.result_type(U.dtype, b.dtype, np.complex128)
    sigmax = np.zeros((p, q), dtype=dtype)
    sigmay = np.zeros((p, q), dtype=dtype)
    DtsAtd = np.zeros(n, dtype=dtype)

    Ut = None
    nrmUt = 1.0
    if opts.Ut is not None:
        Ut = np.asarray(opts.Ut) * scl
        nrmUt = max(_norm(Ut), np.finfo(float).eps)

    out: Dict[str, list] = {
        "mus": [mu],
        "betas": [beta],
        "res": [],
        "itrs": [],
        "f": [],
        "obj": [],
        "reer": [],
        "lam1": [],
        "lam2": [],
        "lam3": [],
        "lam4": [],
        "tau": [],
        "alpha": [],
        "C": [],
        "cnt": [],
        "itr": [np.inf],
    }
    if Ut is not None:
        out["n2re"] = [float(_norm(U - Ut) / nrmUt)]

    gp: Optional[Array] = None

    Ux, Uy = forward_d(U)
    Wx, Wy, lam1 = _tv_shrink(Ux, Uy, beta, opts.TVnorm)

    lam2, lam3, lam4, f, g2, Au, g = _get_g_tvl2(
        U, Ux, Uy, Wx, Wy, lam1, beta, mu, A, b, Atb, sigmax, sigmay
    )

    d = g2 + mu_dbeta * g - DtsAtd

    count = 1
    Q = 1.0
    C = f

    _append_out(out, "f", f)
    _append_out(out, "C", C)
    _append_out(out, "lam1", lam1)
    _append_out(out, "lam2", lam2)
    _append_out(out, "lam3", lam3)
    _append_out(out, "lam4", lam4)

    uup = np.zeros(n, dtype=dtype)
    fst_itr = True

    for ii in range(1, opts.maxit + 1):
        if opts.disp:
            print(f"outer iter = {count}, total iter = {ii}, normU = {_norm(U):.2e}")

        if gp is not None:
            dg = g - gp
            dg2 = g2 - g2p
            ss = float(np.real(_dotc(uup, uup)))
            sy = float(np.real(_dotc(uup, dg2 + mu_dbeta * dg)))
            denom = max(sy, np.finfo(float).eps)
            tau = abs(ss / denom)
            fst_itr = False
        else:
            dx, dy = forward_d(d.reshape((p, q), order="F"))
            dDd = _norm(dx) ** 2 + _norm(dy) ** 2
            Ad = _as_col(A(d, 1))
            denom = dDd + mu_dbeta * float(np.real(_dotc(Ad, Ad)))
            denom = max(denom, np.finfo(float).eps)
            tau = abs(float(np.real(_dotc(d, d))) / denom)
            fst_itr = True

        Up = U.copy()
        gp = g.copy()
        g2p = g2.copy()
        Aup = Au.copy()
        Uxp = Ux.copy()
        Uyp = Uy.copy()

        taud = tau * d
        Uv = _as_col(U) - taud
        if opts.nonneg:
            Uv = np.maximum(np.real(Uv), 0.0)
        U = Uv.reshape((p, q), order="F")
        Ux, Uy = forward_d(U)

        lam2, lam3, lam4, f, g2, Au, g = _get_g_tvl2(
            U, Ux, Uy, Wx, Wy, lam1, beta, mu, A, b, Atb, sigmax, sigmay
        )

        alpha = 1.0
        du = U - Up
        const = float(opts.c * beta * np.real(_dotc(d, taud)))

        cnt = 0
        flag = True
        while np.real(f) > np.real(C - alpha * const):
            if cnt == 5:
                gam = opts.rate_gam * gam
                if opts.disp:
                    print("    count of back tracking attains 5")

                dx, dy = forward_d(d.reshape((p, q), order="F"))
                dDd = _norm(dx) ** 2 + _norm(dy) ** 2
                Ad = _as_col(A(d, 1))
                denom = dDd + mu_dbeta * float(np.real(_dotc(Ad, Ad)))
                denom = max(denom, np.finfo(float).eps)
                tau = abs(float(np.real(_dotc(d, d))) / denom)
                Uv = _as_col(Up) - tau * d
                if opts.nonneg:
                    Uv = np.maximum(np.real(Uv), 0.0)
                U = Uv.reshape((p, q), order="F")
                Ux, Uy = forward_d(U)
                Uxbar = Ux - sigmax / beta
                Uybar = Uy - sigmay / beta
                Wx, Wy, lam1 = _tv_shrink(Uxbar, Uybar, beta, opts.TVnorm)
                lam2, lam3, lam4, f, g2, Au, g = _get_g_tvl2(
                    U, Ux, Uy, Wx, Wy, lam1, beta, mu, A, b, Atb, sigmax, sigmay
                )
                alpha = 0.0
                break

            if flag:
                dg = g - gp
                dg2 = g2 - g2p
                dAu = Au - Aup
                dUx = Ux - Uxp
                dUy = Uy - Uyp
                flag = False

            alpha *= opts.gamma
            U, lam2, lam3, lam4, f, Ux, Uy, Au, g, g2 = _update_g_tvl2(
                p, q, lam1, alpha, beta, mu, Up, du, gp, dg, g2p, dg2,
                Aup, dAu, Wx, Wy, Uxp, dUx, Uyp, dUy, b, sigmax, sigmay
            )
            cnt += 1

        if alpha != 0:
            Uxbar = Ux - sigmax / beta
            Uybar = Uy - sigmay / beta
            Wx, Wy, _ = _tv_shrink(Uxbar, Uybar, beta, opts.TVnorm)
            lam1, lam2, lam4, f, g2 = _update_w_tvl2(
                beta, Wx, Wy, Ux, Uy, sigmax, sigmay, lam1, lam2, lam4, f, opts.TVnorm
            )

        Qp = Q
        Q = gam * Qp + 1.0
        C = (gam * Qp * C + f) / Q
        uup = _as_col(U - Up)
        nrmuup = _norm(uup)

        _append_out(out, "res", nrmuup)
        _append_out(out, "f", f)
        _append_out(out, "C", C)
        _append_out(out, "cnt", cnt)
        _append_out(out, "lam1", lam1)
        _append_out(out, "lam2", lam2)
        _append_out(out, "lam3", lam3)
        _append_out(out, "lam4", lam4)
        _append_out(out, "tau", tau)
        _append_out(out, "alpha", alpha)
        if Ut is not None:
            _append_out(out, "n2re", _norm(U - Ut) / nrmUt)

        nrmup = max(_norm(Up), np.finfo(float).eps)
        RelChg = nrmuup / nrmup

        d = g2 + mu_dbeta * g - DtsAtd

        if RelChg < tol_inn and not fst_itr:
            count += 1
            RelChgOut = _norm(U - rcdU) / nrmup
            _append_out(out, "reer", RelChgOut)
            rcdU = U.copy()
            _append_out(out, "obj", f + lam4)
            if len(out["itrs"]) == 0:
                _append_out(out, "itrs", ii)
            else:
                _append_out(out, "itrs", ii - sum(out["itrs"]))

            if RelChgOut < tol_out or count > opts.maxcnt:
                U = _postprocess_u(U, opts, scl, scaled_b_applied)
                out["itr"] = [ii]
                if opts.disp:
                    print(f"Number of total iterations is {ii}.")
                return U, _finalize_out(out, Ut is not None)

            sigmax, sigmay, lam4, f = _update_mlp_tvl2(
                beta, Wx, Wy, Ux, Uy, sigmax, sigmay, lam4, f
            )

            beta0 = beta
            beta = min(beta * opts.rate_ctn, betaf)
            mu = min(mu * opts.rate_ctn, muf)
            mu_dbeta = mu / beta
            _append_out(out, "mus", mu)
            _append_out(out, "betas", beta)

            f = float(np.real(lam1 + beta * 0.5 * lam2 + mu * 0.5 * lam3 - lam4))
            DtsAtd = -(beta0 / beta) * d
            d = g2 + mu_dbeta * g - DtsAtd

            gp = None
            gam = opts.gam
            Q = 1.0
            C = f

    U = _postprocess_u(U, opts, scl, scaled_b_applied)
    out["itr"] = [opts.maxit]
    if opts.disp:
        print(f"Attain the maximum of iterations {opts.maxit}.")
    return U, _finalize_out(out, Ut is not None)


def _ftvcs_al_tv(A_in: Union[Array, LinearOp, Any], b_in: Array, p: int, q: int, opts: TVAL3Options) -> Tuple[Array, Dict[str, Array]]:
    n = p * q
    A = _make_operator(A_in)
    b = _as_col(b_in)

    mu = float(opts.mu)
    beta = float(opts.beta)
    tol_inn = float(opts.tol_inn)
    tol_out = float(opts.tol)
    gam = float(opts.gam)

    if _check_aat_identity(A, len(b)):
        opts.scale_A = False

    if opts.scale_A:
        mu, A, b = scale_A(n, mu, A, b, opts.consist_mu)

    scl = 1.0
    scaled_b_applied = False
    if opts.scale_b:
        mu, b, scl = scale_b(mu, b, opts.consist_mu)
        scaled_b_applied = True

    Atb = _as_col(A(b, 2))

    muf = mu
    betaf = beta
    U, mu, beta = _init_u(p, q, Atb, scl, opts)
    if mu > muf:
        mu = muf
    if beta > betaf:
        beta = betaf
    mu_dbeta = mu / beta
    rcdU = U.copy()

    dtype = np.result_type(U.dtype, b.dtype, np.complex128)
    sigmax = np.zeros((p, q), dtype=dtype)
    sigmay = np.zeros((p, q), dtype=dtype)
    delta = np.zeros(len(b), dtype=dtype)
    DtsAtd = np.zeros(n, dtype=dtype)

    Ut = None
    nrmUt = 1.0
    if opts.Ut is not None:
        Ut = np.asarray(opts.Ut) * scl
        nrmUt = max(_norm(Ut), np.finfo(float).eps)

    out: Dict[str, list] = {
        "mus": [mu],
        "betas": [beta],
        "res": [],
        "itrs": [],
        "f": [],
        "obj": [],
        "reer": [],
        "lam1": [],
        "lam2": [],
        "lam3": [],
        "lam4": [],
        "lam5": [],
        "tau": [],
        "alpha": [],
        "C": [],
        "cnt": [],
        "itr": [np.inf],
    }
    if Ut is not None:
        out["n2re"] = [float(_norm(U - Ut) / nrmUt)]

    gp: Optional[Array] = None

    Ux, Uy = forward_d(U)
    Wx, Wy, lam1 = _tv_shrink(Ux, Uy, beta, opts.TVnorm)

    lam2, lam3, lam4, lam5, f, g2, Au, g = _get_g_tv(
        U, Ux, Uy, Wx, Wy, lam1, beta, mu, A, b, Atb, sigmax, sigmay, delta
    )

    d = g2 + mu_dbeta * g - DtsAtd

    count = 1
    Q = 1.0
    C = f

    _append_out(out, "f", f)
    _append_out(out, "C", C)
    _append_out(out, "lam1", lam1)
    _append_out(out, "lam2", lam2)
    _append_out(out, "lam3", lam3)
    _append_out(out, "lam4", lam4)
    _append_out(out, "lam5", lam5)

    uup = np.zeros(n, dtype=dtype)
    fst_itr = True

    for ii in range(1, opts.maxit + 1):
        if opts.disp:
            print(f"outer iter = {count}, total iter = {ii}, normU = {_norm(U):.2e}")

        if gp is not None:
            dg = g - gp
            dg2 = g2 - g2p
            ss = float(np.real(_dotc(uup, uup)))
            sy = float(np.real(_dotc(uup, dg2 + mu_dbeta * dg)))
            denom = max(sy, np.finfo(float).eps)
            tau = abs(ss / denom)
            fst_itr = False
        else:
            dx, dy = forward_d(d.reshape((p, q), order="F"))
            dDd = _norm(dx) ** 2 + _norm(dy) ** 2
            Ad = _as_col(A(d, 1))
            denom = dDd + mu_dbeta * float(np.real(_dotc(Ad, Ad)))
            denom = max(denom, np.finfo(float).eps)
            tau = abs(float(np.real(_dotc(d, d))) / denom)
            fst_itr = True

        Up = U.copy()
        gp = g.copy()
        g2p = g2.copy()
        Aup = Au.copy()
        Uxp = Ux.copy()
        Uyp = Uy.copy()

        taud = tau * d
        Uv = _as_col(U) - taud
        if opts.nonneg:
            Uv = np.maximum(np.real(Uv), 0.0)
        U = Uv.reshape((p, q), order="F")
        Ux, Uy = forward_d(U)

        lam2, lam3, lam4, lam5, f, g2, Au, g = _get_g_tv(
            U, Ux, Uy, Wx, Wy, lam1, beta, mu, A, b, Atb, sigmax, sigmay, delta
        )

        alpha = 1.0
        du = U - Up
        const = float(opts.c * beta * np.real(_dotc(d, taud)))

        cnt = 0
        flag = True
        while np.real(f) > np.real(C - alpha * const):
            if cnt == 5:
                gam = opts.rate_gam * gam
                if opts.disp:
                    print("    count of back tracking attains 5")

                dx, dy = forward_d(d.reshape((p, q), order="F"))
                dDd = _norm(dx) ** 2 + _norm(dy) ** 2
                Ad = _as_col(A(d, 1))
                denom = dDd + mu_dbeta * float(np.real(_dotc(Ad, Ad)))
                denom = max(denom, np.finfo(float).eps)
                tau = abs(float(np.real(_dotc(d, d))) / denom)
                Uv = _as_col(Up) - tau * d
                if opts.nonneg:
                    Uv = np.maximum(np.real(Uv), 0.0)
                U = Uv.reshape((p, q), order="F")
                Ux, Uy = forward_d(U)
                Uxbar = Ux - sigmax / beta
                Uybar = Uy - sigmay / beta
                Wx, Wy, lam1 = _tv_shrink(Uxbar, Uybar, beta, opts.TVnorm)
                lam2, lam3, lam4, lam5, f, g2, Au, g = _get_g_tv(
                    U, Ux, Uy, Wx, Wy, lam1, beta, mu, A, b, Atb, sigmax, sigmay, delta
                )
                alpha = 0.0
                break

            if flag:
                dg = g - gp
                dg2 = g2 - g2p
                dAu = Au - Aup
                dUx = Ux - Uxp
                dUy = Uy - Uyp
                flag = False

            alpha *= opts.gamma
            U, lam2, lam3, lam4, lam5, f, Ux, Uy, Au, g, g2 = _update_g_tv(
                p, q, lam1, alpha, beta, mu, Up, du, gp, dg, g2p, dg2,
                Aup, dAu, Wx, Wy, Uxp, dUx, Uyp, dUy, b, sigmax, sigmay, delta
            )
            cnt += 1

        if alpha != 0:
            Uxbar = Ux - sigmax / beta
            Uybar = Uy - sigmay / beta
            Wx, Wy, _ = _tv_shrink(Uxbar, Uybar, beta, opts.TVnorm)
            lam1, lam2, lam4, f, g2 = _update_w_tv(
                beta, Wx, Wy, Ux, Uy, sigmax, sigmay, lam1, lam2, lam4, f, opts.TVnorm
            )

        Qp = Q
        Q = gam * Qp + 1.0
        C = (gam * Qp * C + f) / Q
        uup = _as_col(U - Up)
        nrmuup = _norm(uup)

        _append_out(out, "res", nrmuup)
        _append_out(out, "f", f)
        _append_out(out, "C", C)
        _append_out(out, "cnt", cnt)
        _append_out(out, "lam1", lam1)
        _append_out(out, "lam2", lam2)
        _append_out(out, "lam3", lam3)
        _append_out(out, "lam4", lam4)
        _append_out(out, "lam5", lam5)
        _append_out(out, "tau", tau)
        _append_out(out, "alpha", alpha)
        if Ut is not None:
            _append_out(out, "n2re", _norm(U - Ut) / nrmUt)

        nrmup = max(_norm(Up), np.finfo(float).eps)
        RelChg = nrmuup / nrmup

        d = g2 + mu_dbeta * g - DtsAtd

        if RelChg < tol_inn and not fst_itr:
            count += 1
            RelChgOut = _norm(U - rcdU) / nrmup
            _append_out(out, "reer", RelChgOut)
            rcdU = U.copy()
            _append_out(out, "obj", f + lam4 + lam5)
            if len(out["itrs"]) == 0:
                _append_out(out, "itrs", ii)
            else:
                _append_out(out, "itrs", ii - sum(out["itrs"]))

            if RelChgOut < tol_out or count > opts.maxcnt:
                U = _postprocess_u(U, opts, scl, scaled_b_applied)
                out["itr"] = [ii]
                if opts.disp:
                    print(f"Number of total iterations is {ii}.")
                return U, _finalize_out(out, Ut is not None)

            sigmax, sigmay, delta, lam4, lam5, f = _update_mlp_tv(
                beta, mu, Wx, Wy, Ux, Uy, Au, b, sigmax, sigmay, delta, lam4, lam5, f
            )

            beta0 = beta
            beta = min(beta * opts.rate_ctn, betaf)
            mu = min(mu * opts.rate_ctn, muf)
            mu_dbeta = mu / beta
            _append_out(out, "mus", mu)
            _append_out(out, "betas", beta)

            f = float(np.real(lam1 + beta * 0.5 * lam2 + mu * 0.5 * lam3 - lam4 - lam5))
            DtsAtd = -(beta0 / beta) * d
            d = g2 + mu_dbeta * g - DtsAtd

            gp = None
            gam = opts.gam
            Q = 1.0
            C = f

    U = _postprocess_u(U, opts, scl, scaled_b_applied)
    out["itr"] = [opts.maxit]
    if opts.disp:
        print(f"Attain the maximum of iterations {opts.maxit}.")
    return U, _finalize_out(out, Ut is not None)


def tval3(
    A: Union[Array, LinearOp, Any],
    b: Array,
    p: int,
    q: int,
    opts: Optional[Dict[str, Any]] = None,
) -> Tuple[Array, Dict[str, Array]]:
    """Solve TV / TV-L2 recovery with the TVAL3 algorithm.

    Args:
        A: Matrix, callable A(x, mode), or an object with .times/.trans.
        b: Observation vector.
        p: Output image/signal first dimension.
        q: Output image/signal second dimension.
        opts: Optional dictionary with TVAL3 options.

    Returns:
        U: Reconstructed p-by-q array.
        out: Iteration log dictionary (similar fields to MATLAB out struct).
    """
    parsed_opts = _merge_opts(opts)
    if parsed_opts.TVL2:
        return _ftvcs_al_tvl2(A, b, p, q, parsed_opts)
    return _ftvcs_al_tv(A, b, p, q, parsed_opts)


def fp1d(x: Array, picks: Array, n: int) -> Array:
    x = _as_col(x)
    if len(x) != n:
        raise ValueError("size of x not correct in fp1d")
    Fx = np.fft.fft(x)
    Fx = Fx[np.asarray(picks, dtype=int)]
    return np.concatenate((np.real(Fx), np.imag(Fx)))


def fp_t1d(y: Array, picks: Array, n: int) -> Array:
    y = _as_col(y)
    rP = len(picks)
    if len(y) != 2 * rP:
        raise ValueError("size not correct in fp_t1d")
    yc = y[:rP] + 1j * y[rP:]
    out = np.zeros(n, dtype=complex)
    out[np.asarray(picks, dtype=int)] = yc
    return np.real(np.fft.ifft(out))


def fp2d(x: Array, picks: Array, m: int, n: int) -> Array:
    x = np.asarray(x)
    if x.ndim == 1:
        if len(x) != m * n:
            raise ValueError("size of x not correct in fp2d")
        x = x.reshape((m, n), order="F")
    elif x.shape != (m, n):
        raise ValueError("size of x not correct in fp2d")

    Fx = np.fft.fft2(x) / np.sqrt(m * n)
    Fx = Fx.reshape(-1, order="F")[np.asarray(picks, dtype=int)]
    return np.concatenate((np.real(Fx), np.imag(Fx)))


def fp_t2d(y: Array, picks: Array, m: int, n: int) -> Array:
    y = _as_col(y)
    rP = len(picks)
    if len(y) != 2 * rP:
        raise ValueError("size not correct in fp_t2d")
    yc = y[:rP] + 1j * y[rP:]
    out = np.zeros(m * n, dtype=complex)
    out[np.asarray(picks, dtype=int)] = yc
    out = out.reshape((m, n), order="F")
    out = np.real(np.fft.ifft2(out) * np.sqrt(m * n))
    return out.reshape(-1, order="F")


def getA(m: int, p: int, q: int, picks: Array, mtx: str, dim: int) -> Tuple[Callable[[Array], Array], Callable[[Array], Array]]:
    if mtx == "randn":
        B = np.random.randn(m, p * q)
        Q, _ = np.linalg.qr(B.T, mode="reduced")
        B = Q.T
        return (lambda x: B @ _as_col(x), lambda y: B.conj().T @ _as_col(y))

    if mtx == "PF":
        if dim == 2:
            return (
                lambda x: fp2d(x, picks, p, q),
                lambda y: fp_t2d(y, picks, p, q),
            )
        if dim == 1:
            return (
                lambda x: fp1d(x, picks, p),
                lambda y: fp_t1d(y, picks, p),
            )
    raise ValueError("Unknown measurement setup in getA")


def fwhtrans(x: Array) -> Array:
    """Fast Walsh-Hadamard transform in sequency order (ported from fWHtrans.cpp)."""
    xv = _as_col(x)
    if np.iscomplexobj(xv):
        if np.max(np.abs(np.imag(xv))) > 1e-12:
            raise ValueError("fwhtrans expects real input.")
        xv = np.real(xv)
    v_in = xv.astype(float, copy=False)
    n = len(v_in)
    p = int(np.ceil(np.log2(max(n, 1))))
    N = 1 << p

    v_ext = np.zeros(N, dtype=float)
    v_ext[:n] = v_in
    v_out = np.zeros(N, dtype=float)

    for i in range(0, N - 1, 2):
        a = v_ext[i]
        b = v_ext[i + 1]
        v_ext[i] = a + b
        v_ext[i + 1] = a - b

    L = 1
    for _ in range(2, p + 1):
        M = 1 << L
        J = 0
        K = 0
        while K < N - 1:
            for j in range(J, J + M - 1, 2):
                v_out[K] = v_ext[j] + v_ext[j + M]
                v_out[K + 1] = v_ext[j] - v_ext[j + M]
                v_out[K + 2] = v_ext[j + 1] - v_ext[j + 1 + M]
                v_out[K + 3] = v_ext[j + 1] + v_ext[j + 1 + M]
                K += 4
            J += 2 * M
        v_ext, v_out = v_out, v_ext
        L += 1

    return v_ext / N


def ifwhtrans(x: Array) -> Array:
    y = fwhtrans(x)
    return y * len(y)


def A_fwh(x: Array, omega: Array, perm: Array) -> Array:
    x = _as_col(x)
    N = len(x)
    fx = fwhtrans(x[np.asarray(perm, dtype=int)]) * np.sqrt(N)
    return fx[np.asarray(omega, dtype=int)]


def At_fwh(b: Array, omega: Array, perm: Array) -> Array:
    N = len(perm)
    fx = np.zeros(N, dtype=float)
    fx[np.asarray(omega, dtype=int)] = _as_col(b) / np.sqrt(N)
    x = np.zeros(N, dtype=float)
    tmp = ifwhtrans(fx)
    x[np.asarray(perm, dtype=int)] = tmp[:N]
    return x


def is_in_interval(val: float, lb: float, ub: float, endpoints_ok: bool) -> bool:
    if not np.isscalar(val):
        return False
    if endpoints_ok:
        return lb <= val <= ub
    return lb < val < ub


def mri_mask(n: int, beams: int) -> Array:
    try:
        from scipy.ndimage import rotate
    except Exception as exc:  # pragma: no cover - optional utility
        raise ImportError("mri_mask requires scipy (scipy.ndimage.rotate).") from exc

    m = int(np.ceil(np.sqrt(2) * n))
    aux = np.zeros((m, m), dtype=float)
    ima = np.zeros((m, m), dtype=float)
    aux[int(round(m / 2)), :] = 1.0
    angle = 180.0 / beams
    angles = np.arange(0.0, 180.0, angle)
    for ang in angles:
        ima += rotate(aux, ang, reshape=False, order=0)

    c = int(round(m / 2))
    s = n // 2
    ima = ima[c - s : c + s, c - s : c + s]
    return (ima > 0).astype(float)


if __name__ == "__main__":
    # Minimal smoke test mirroring demo.m structure with a synthetic phantom-like image.
    rng = np.random.default_rng(42)
    n = 64
    p = q = n
    ratio = 0.3
    m = int(round(ratio * n * n))

    # Synthetic piecewise-constant test image.
    I = np.zeros((n, n))
    I[16:48, 16:48] = 1.0
    I[24:40, 24:40] = 0.3

    A = rng.random((m, p * q)) - 0.5
    b = A @ I.reshape(-1, order="F")

    opts = {
        "mu": 2**8,
        "beta": 2**5,
        "tol": 1e-3,
        "maxit": 120,
        "TVnorm": 1,
        "nonneg": True,
        "disp": True,
    }

    U, out = tval3(A, b, p, q, opts)
    rel_err = _norm(U - I) / max(_norm(I), np.finfo(float).eps)
    print(f"Smoke test done. Relative error: {100.0 * rel_err:.2f}%")
    print(f"Iterations used: {int(out['itr'][0])}")
