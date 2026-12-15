"""Replay the audit from NPZ data. Training and primary scoring modules are never imported."""

from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import argparse
import ctypes as C
import csv
import hashlib
import os
import subprocess
import sys
import tempfile

import numpy as np

base = Path(__file__).resolve().parent
d = base.parent
tol = 1.0e-9


def build(tmp):
    windows = os.name == "nt"
    mac = sys.platform == "darwin"
    path = Path(tmp) / (
        "audit.dll" if windows else "audit.dylib" if mac else "audit.so"
    )
    flags = (
        ["-shared", "-static"]
        if windows
        else ["-dynamiclib" if mac else "-shared", "-fPIC"]
    )
    subprocess.run(
        [
            os.environ.get("CXX", "g++"),
            "-O3",
            "-std=c++14",
            *flags,
            str(base / "audit.cpp"),
            "-o",
            str(path),
        ],
        check=True,
        cwd=tmp,
    )
    return str(path)


def load_worker(path):
    global lib
    lib = C.CDLL(path)
    V = C.c_void_p
    lib.gain.argtypes = [V] * 6
    lib.optimal.argtypes = [C.c_int, V, V, C.c_int, V]
    lib.gain.restype = lib.optimal.restype = C.c_double


def validate(p, side, stack=False):
    n = 6 if side else 21
    if p.ndim == 2:
        assert not stack and p.dtype == np.uint8 and p.shape == (n, 2**18)
        assert p.max() <= 18
        return
    assert p.dtype == np.float64 and p.shape == (
        ((9,) if stack else ()) + (n, 19, 19, 19)
    )
    assert np.isfinite(p).all() and p.min() >= 0
    for turn in range(side, 19, 2):
        last = np.arange(turn, 19 if turn else 1)
        legal = (np.arange(19) > last[:, None]) | (
            (last[:, None] > 0) & (np.arange(19) == 0)
        )
        states = p[..., turn, last, :]
        assert not np.any(states[..., ~legal])
        assert np.max(abs(states.sum(-1) - 1)) < 1.0e-9


def fit(obs, side):
    """Recover smoothed counts and eight EM sweeps only from locally visible fields."""
    z = obs[obs[:, 0] == 1 - side].astype(int)
    true = z[:, 2] == ((z[:, 3:] > 0).sum(1) % 2)
    last = z[:, 3:].max(1)
    doub = np.array([(i, j) for i in range(6) for j in range(i, 6)])
    if side == 0:
        allhands = doub
        single = z[:, 1, None]
        double = doub[None, :, :]
        prior = (1 + (doub[:, 0] != doub[:, 1])) / 36
    else:
        allhands = np.arange(6)
        single = allhands[None, :]
        double = doub[z[:, 1], None, :]
        prior = np.ones(6) / 6

    def cnt(a):
        return ((a == (last[:, None] - 1) % 6) | (a == 5)).astype(int)

    matches = cnt(double[:, :, 0]) + cnt(double[:, :, 1]) + cnt(single)
    valid = (matches > (last[:, None] - 1) // 6) == true[:, None]
    assert valid.any(1).all()
    N = len(allhands)
    mask = np.zeros((N, 19, 19, 19))
    action = np.arange(19)
    c = []
    g = []
    for turn in range(side, 19, 2):
        use = np.flatnonzero(z[:, 3 + turn] != -1)
        c.append(use)
        prev = z[use, 2 + turn] if turn else np.zeros(len(use), int)
        g.append(turn * 361 + prev * 19 + z[use, 3 + turn])
        for old in range(turn, 19) if turn else [0]:
            legal = (action > old) | ((old != 0) & (action == 0))
            mask[:, turn, old, :] = 2 * legal / legal.sum()
    idx = np.concatenate(c)
    code = np.concatenate(g)

    def normalize(m):
        den = m.sum(-1, keepdims=True)
        return m / np.maximum(1e-300, den)

    counts = np.bincount(code, minlength=6859).reshape(1, 19, 19, 19)
    baseline = normalize(mask + counts)
    m = baseline.copy()
    for iteration in range(8):
        post = prior * valid
        for j in range(len(c)):
            post[c[j]] *= m.reshape(N, -1)[:, g[j]].T
        post = normalize(post)
        v = np.stack(
            [np.bincount(code, weights=post[idx, i], minlength=6859) for i in range(N)]
        ).reshape(mask.shape)
        m = normalize(v + mask)
    return baseline, m


def ptr(a):
    assert a.flags.c_contiguous
    return a.ctypes.data


def best(s, p, w):
    x = ptr(p)
    return lib.optimal(
        s, x if p.ndim > 2 else None, x if p.ndim == 2 else None, len(w), ptr(w)
    )


def gap(x, y, w=np.ones(1)):
    return best(0, y, w) + best(1, x, w) - 1


def probe(p, q, x, y):
    r = [ptr(p), ptr(q)]
    args = (r + [None, None]) if p.ndim > 2 else ([None, None] + r)
    return lib.gain(*args, ptr(x), ptr(y))


def run(seed):
    f = seed >= 9200
    names = (
        ["tuned", "counts", "em", "uniform"] if f else ["public", "tuned", "uniform"]
    )
    with np.load(d / ("followup" if f else "raw") / f"{seed}.npz") as npz:
        data = dict(npz)
    out = []
    endpoints = {}
    residual = []
    for name in names:
        for side, field in enumerate("xy"):
            validate(data[name + "_" + field], side, True)
        for side, field in enumerate("pq"):
            validate(data[name + "_" + field], side)
        wt = data[name + "_w"]
        assert wt.dtype == np.float64 and wt.shape == (9,)
        endpoints["gap_" + name] = gap(data[name + "_x"], data[name + "_y"], wt)
    if f:
        assert data["obs"].shape == (131072, 22)
        xhat, yhat = [fit(data["obs"], side) for side in (0, 1)]
        for i, model in enumerate(("counts", "em")):
            gold = gap(xhat[i], yhat[i])
            got = probe(data[model + "_p"], data[model + "_q"], xhat[i], yhat[i])
            residual.append(abs(got - gold))
            assert residual[-1] < tol
    n = 5 * (96 if f else 48)
    for j, name in enumerate(names):
        g = lambda key: data[name + "_" + key]
        x, y, a, w, S, Y, p, q = map(g, "x y a w S Y p q".split())
        assert (
            Y.shape == S.shape == (8, 8192)
            and np.all(abs(Y) == 1)
            and np.all((S == 0) | (S == 1))
        )
        assert a.shape == (8,)
        assert np.array_equal(x[0], data["tuned_x"][0]) and np.array_equal(
            y[0], data["tuned_y"][0]
        )
        if j < len(names) - 1 or f:
            assert list(data["commit"][2 * j : 2 * j + 2]) == [
                hashlib.sha256(z.tobytes()).hexdigest() for z in (p, q)
            ]
        assert np.array_equal(a, np.where(Y.sum(1) > 0.15 * 8192, 0.2, 0.005))
        assert np.allclose(
            w,
            [np.prod(1 - a)] + [r * np.prod(1 - a[i + 1 :]) for i, r in enumerate(a)],
            atol=1e-14,
            rtol=0,
        )
        if name == "uniform":
            continue
        F = g("holdout")
        assert F.shape == (32768,) and np.all(abs(F) == 1)
        H = gap(p, q)
        R = dict(
            seed=seed,
            policy=name,
            H=H,
            fast=sum(a == 0.2),
            last_a=a[-1],
            sample=Y.mean(),
            frozen_score=F.mean(),
            fresh=F.mean() - np.sqrt(2 * np.log(40 * n) / 32768),
        )
        R.update(endpoints)
        R["delta"] = endpoints["gap_" + name]
        for m in names:
            x1, y1, w1 = [data[m + "_" + ky] for ky in "xyw"]
            gg = np.array([probe(p, q, u, v) for u, v in zip(x1, y1)])
            R["G_" + m] = gg @ w1

            if m == name:
                G = R["G"] = gg @ w
                R["start"] = gg[0]
                hist = [gg[0]]
                for b in range(1, 9):
                    hist.append((1 - a[b - 1]) * hist[-1] + a[b - 1] * gg[b])
                assert abs(G - hist[-1]) < 1e-10
                R["avg"] = np.mean(hist[:8])
                for k in (1, 2, 4, 8):
                    r = np.array([np.prod(1 - a[-h:]) for h in range(1, k + 1)])
                    c = np.sqrt(2 * np.log(40 * n) / (8192 * k))
                    mean = Y[-k:].mean()
                    assert abs(mean - np.mean(hist[-1 - k : -1])) <= c
                    L = mean - c
                    for nm, val in [
                        ("drift", L - 2 * sum(a[-k:])),
                        ("average", L - 2 + 2 * r.mean()),
                        ("free", (L + 1) / np.mean(1 / r) - 1),
                        ("exact", (L + H) / np.mean(1 / r) - H),
                    ]:
                        if k == 1:
                            R["last_" + nm] = val
                        if nm not in R or val > R[nm]:
                            R[nm] = val
                            R["k_" + nm] = k
                R["pooled"] = L
                assert abs(F.mean() - G) <= np.sqrt(2 * np.log(40 * n) / 32768)
        out.append(R)
    return out, residual


def compare(group, values):
    with (d / (group + ".csv")).open(encoding="utf8", newline="") as f:
        rows = list(csv.DictReader(f))
    ref = {(int(v["seed"]), v["policy"]): v for v in rows}
    keys = {(v["seed"], v["policy"]) for v in values}
    assert set(ref) == keys and len(keys) == len(rows) == len(values)
    errors = [0.0, 0.0]
    for r in values:
        a = ref[r["seed"], r["policy"]]
        assert set(a) == set(r)
        for k, v in r.items():
            if k == "policy":
                continue
            delta = abs(float(a[k]) - v)
            assert delta < tol, (r["seed"], r["policy"], k, a[k], v)
            ix = int(k.startswith("gap_") or k == "delta")
            errors[ix] = max(errors[ix], delta)
    print(
        group,
        "rows",
        len(values),
        "max error %.3g, mixture gap %.3g" % tuple(errors),
        flush=True,
    )
    print("policy       total eligible drift average H1 exact lastH frozen")
    for m in [*dict.fromkeys(r["policy"] for r in values), "all"]:
        arr = [r for r in values if m in (r["policy"], "all")]
        print(
            "%-12s" % m,
            *[
                "%5d" % v
                for v in [len(arr)]
                + [
                    sum(r[k] > 0.03 for r in arr)
                    for k in "G drift average free exact last_exact fresh".split()
                ]
            ],
        )
    print(
        "Pooled diagnostic: undercoverage",
        sum(r["pooled"] > r["G"] for r in values),
        "false discoveries",
        sum(r["pooled"] > 0.03 >= r["G"] for r in values),
    )
    if group == "followup":
        val = lambda m: np.array([r["G_uniform"] for r in values if r["policy"] == m])
        ix = np.random.default_rng(1235).integers(0, 32, (20000, 32))
        for m in ("counts", "tuned"):
            z = val("em") - val(m)
            lo, hi = np.quantile(z[ix].mean(axis=1), [0.025, 0.975])
            print(
                "EM minus %s, common control: %.5f [%.5f, %.5f]" % (m, z.mean(), lo, hi)
            )


def main():
    if not __debug__:
        raise RuntimeError("Run without -O or PYTHONOPTIMIZE")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", type=int, default=1)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(prefix="dice_audit_") as tmp:
        path = build(tmp)
        with ProcessPoolExecutor(
            args.jobs, initializer=load_worker, initargs=(path,)
        ) as pool:
            for group, seeds in [
                ("results", range(9100, 9124)),
                ("followup", range(9200, 9232)),
            ]:
                vals = []
                res = []
                for i, (rows, r) in enumerate(pool.map(run, seeds), 1):
                    vals.extend(rows)
                    res.extend(r)
                    if i % 8 == 0:
                        print(group, i, "seeds checked", flush=True)
                compare(group, vals)
                if res:
                    print("Public-data refits", len(res), "max error %.3g" % max(res))
    print(
        "PASS: 56 archives, 144 scored branches, 200 mixture gaps, 64 fitted responses."
    )


if __name__ == "__main__":
    main()
