"""Independent, offline, exact Liar's Dice evaluator. No training dependencies."""
import atexit
import ctypes as ct
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import threading

import numpy as np


_lib = None
_lock = threading.Lock()
_ptr = ct.POINTER(ct.c_double)
_act = ct.POINTER(ct.c_uint8)


def _library():
    global _lib
    with _lock:
        if _lib is None:
            tmp = tempfile.TemporaryDirectory(prefix="dice_eval_")
            windows = os.name == "nt"
            src = Path(__file__).with_name("dice.cpp").resolve()
            path = Path(tmp.name) / ("dice.dll" if windows else "dice.so")
            flags = (["-shared", "-static", "-static-libgcc", "-static-libstdc++"] if windows
                     else ["-dynamiclib" if sys.platform == "darwin" else "-shared", "-fPIC"])
            subprocess.run([os.environ.get("CXX", "g++"), "-O3", "-std=c++14", *flags,
                            str(src), "-o", str(path)], check=True)
            lib = ct.CDLL(str(path))
            lib.dice_value.argtypes = [_ptr, _ptr]
            lib.dice_value.restype = ct.c_double
            lib.dice_best.argtypes = [_ptr, _ptr, _ptr]
            lib.dice_best.restype = None
            lib.dice_best_mix.argtypes = [_ptr, _ptr, _ptr, ct.c_int, _ptr, _ptr]
            lib.dice_best_mix.restype = None
            lib.dice_oracle.argtypes = [_ptr, _ptr, _act, _act, _act, _act, _ptr]
            lib.dice_oracle.restype = None
            lib.dice_tree.argtypes = [_ptr, _ptr, _act, _act]
            lib.dice_tree.restype = ct.c_double
            atexit.register(tmp.cleanup)
            if windows:  # release the Windows file lock before cleaning up
                from _ctypes import FreeLibrary
                atexit.register(FreeLibrary, lib._handle)
            _lib = lib
        return _lib


def _states(seat):
    d, b = np.array([(d, b) for d in range(seat, 19, 2)
                     for b in range(d, 19 if d else 1)]).T
    a = np.arange(19)[None, :]
    legal = (a > b[:, None]) | ((a == 0) & (b[:, None] > 0))
    return d, b, legal


_STATES = _states(0), _states(1)


def _policy(policy, seat):
    """Check all legal decision states, including ones with zero reach."""
    shape = ((21, 6)[seat], 19, 19, 19)
    z = np.asarray(policy)
    if z.shape != shape:
        raise ValueError(f"seat {seat}: expected {shape}, got {z.shape}")
    d, b, legal = _STATES[seat]
    s = np.asarray(z[:, d, b], dtype=np.float64)
    if not (np.isfinite(s).all() and s.min() >= 0 and (s[:, ~legal] == 0).all()):
        raise ValueError(f"seat {seat}: negative, nonfinite or illegal action probability")
    norm = s.sum(axis=-1, keepdims=True)
    if np.max(np.abs(norm - 1)) > 1e-5:
        raise ValueError(f"seat {seat}: distribution not normalized")
    out = np.zeros(shape, dtype=np.float64)
    out[:, d, b] = s / norm
    return out


def _data(x):
    return x.ctypes.data_as(_ptr)  # keeps the referenced ndarray alive


def _masks():
    last = np.zeros(2**18, dtype=np.uint8)
    parity = np.zeros_like(last)
    for a in range(1, 19):
        h = 1 << (a-1)
        last[h:2*h] = a
        parity[h:2*h] = 1 - parity[:h]
    return last, (parity == 0, parity == 1)


_LAST, _ACTIVE = _masks()


def _inputs(policy, seat):
    a = np.asarray(policy)
    if a.ndim != 2:
        return _data(_policy(a, seat)), None
    if a.shape != ((21, 6)[seat], 2**18) or a.dtype != np.uint8:
        raise ValueError(f"seat {seat}: expected uint8 table [hands, 2**18]")
    t = np.ascontiguousarray(a)
    if ((seat == 0 and (t[:, 0] == 0).any()) or t.max() > 18 or
            ((t > 0) & (t <= _LAST) & _ACTIVE[seat]).any()):
        raise ValueError(f"seat {seat}: illegal full-history action")
    return None, t.ctypes.data_as(_act)


def _args(p, q):
    s, x = _inputs(p, 0)
    t, y = _inputs(q, 1)
    return s, t, x, y


def value(p, q):
    """Pr(row wins | fixed policy pair p, q)."""
    s, t, x, y = _args(p, q)
    if x is None and y is None:
        return _library().dice_value(s, t)
    return _library().dice_tree(s, t, x, y)


def best(p, q):
    """Return (max_x xAq, min_y pAy), allowing every public history and own hand."""
    out = (ct.c_double * 2)()
    s, t, x, y = _args(p, q)
    if x is None and y is None:
        _library().dice_best(s, t, out)
    else:
        _library().dice_oracle(s, t, x, y, None, None, out)
    return tuple(out)


def br_pair(p, q):
    """Full-history pure BRs (against q, against p), as uint8[hand, bid_mask].

    Mask bit b-1 denotes a previous bid b. A zero action means call. Opposite
    parity entries are padding. Unreached histories off the fixed opponent's
    support use a legal call. Ties use the lowest action index.
    """
    row, col = (np.zeros((n, 2**18), dtype=np.uint8) for n in (21, 6))
    _library().dice_oracle(*_args(p, q), row.ctypes.data_as(_act),
                           col.ctypes.data_as(_act), (ct.c_double * 2)())
    return row, col


def gap(p, q):
    """Full best-response gap H, in [0,1] up to roundoff."""
    hi, lo = best(p, q)
    return hi - lo


def best_mix(ps, qs, weights):
    """As best(), with a hidden pre-deal snapshot index and common mixture law."""
    w = np.asarray(weights, dtype=np.float64)
    n = len(w)
    if not (w.ndim == 1 and 1 <= n <= 10000 and n == len(ps) == len(qs)
            and np.isfinite(w).all() and w.min() >= 0 and abs(w.sum() - 1.) <= 1e-5):
        raise ValueError("expected a probability vector matching both policy stacks")
    xs = np.stack([_policy(p, 0) for p in ps])
    ys = np.stack([_policy(q, 1) for q in qs])
    scratch = np.empty((20, n, 21), dtype=np.float64)
    out = (ct.c_double * 2)()
    _library().dice_best_mix(_data(xs), _data(ys), _data(w / w.sum()), n, _data(scratch), out)
    return tuple(out)


def gap_mix(ps, qs, weights):
    """Full gap of a hidden deployment mixture, not an average of gaps."""
    hi, lo = best_mix(ps, qs, weights)
    return hi - lo
