"""Retrain the two additional cohorts and verify every stored sufficient statistic."""
import argparse
import hashlib
import os
from pathlib import Path
from copy import deepcopy
import sys
import tempfile
for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[name] = "1"
import numpy as np
import torch

ROOT = Path(__file__).resolve().parent
sys.path[:0] = [str(ROOT.parent / part) for part in ("dice", "bids")]
import respond
from evalgame import value, gap
import run as go
from game import Bids

N = 32768
SEEDS = [*range(9300, 9364), *range(22600, 22632)]
LOOKS = np.r_[0, 2**np.arange(5, 16)]
PREFIX = np.unique(np.r_[LOOKS, np.maximum(0, LOOKS - 512)])


def rng(*keys):
    return np.random.default_rng(np.random.SeedSequence(keys))


def compress(name, meta, streams, coins):
    a, old, new, gain, H, ref = meta
    assert abs((1 - a)*old + a*new - gain) < 1e-10 and new >= -H - 1e-10
    entry = {"method": name, "params": np.array([a, H, ref]),
             "truth": np.array([old, new, gain]), "coin_wins": int(coins)}
    for label, y in streams.items():
        assert len(y) == (8192 if label == "old" else N)
        assert np.isin(y, [-1, 0, 1]).all()
        grid = ([8192] if label == "old" else PREFIX if label in ("direct", "aggregate") else LOOKS)
        counts = [np.bincount(y[:m].astype(int)+1, minlength=3) for m in grid]
        entry[label] = np.asarray(counts, dtype=np.int32)
    return entry


def dice(seed):
    with tempfile.TemporaryDirectory() as tmp:
        respond.OUT = Path(tmp)
        respond.run(seed)
        with np.load(respond.OUT / f"{seed}.npz") as f:
            for k, name in enumerate(respond.LOCK):
                def get(field):
                    return f[name+"_"+field]
                p, q = get("p"), get("q")
                for i, v in enumerate([p, q]):
                    assert hashlib.sha256(v.tobytes()).hexdigest() == f["commit"][2*k+i]
                pool = list(zip(get("x"), get("y")))
                w = get("w")
                g = np.asarray([value(p, y) - value(x, q) for x, y in pool])
                assert np.array_equal(get("a"), np.where(get("Y").mean(1) > .15, .20, .005))
                a = float(get("a")[-1])
                assert a == w[-1]
                old = w[:-1] @ g[:-1] / (1 - a)
                meta = (a, old, g[-1], w @ g, gap(p, q), 0.)
                obs = {"old": get("Y")[-1]}
                for j, (s, policies, weights) in enumerate([
                    ("direct", pool, w), ("candidate", pool[-1:], [1.])
                ]):
                    obs[s] = respond.against(rng(7805, seed, k, j), N, (p, q), policies, weights)[3]
                yield name, meta, obs


def residual(g, opp):
    plans = [(v - .8*g.ref)/.2 for v in opp]
    for p in plans:
        assert p.min() > -1e-11
        p[p < 0] = 0.
        g.check(p)
    return plans


def bids(seed, g):
    torch.manual_seed(seed)
    nets, dep, hist = go.train(g, seed)
    a = .25
    for k, (name, p) in enumerate(zip(go.METHODS[:-1], go.propose(g, hist)[:-1])):
        live = np.random.default_rng([seed, 1, 1])
        trained, y = deepcopy(nets), dep
        for _ in range(8):
            old = g.gain(p, y)
            records = go.observe(g, live, p, y)
            candidate = go.update(g, trained, records)
            y = [(1-a)*u + a*v for u, v in zip(y, candidate)]
        ref = g.gain(p, [g.ref, g.ref])
        meta = (a, old, g.gain(p, candidate), g.gain(p, y), g.gap(p), ref)
        obs = {"old": np.concatenate([t[2] for t in records])}
        for j, (s, z) in enumerate([
            ("direct", y), ("candidate", candidate),
            ("stripped", residual(g, candidate)), ("aggregate", residual(g, y))
        ]):
            if j >= 2:
                parent = candidate if j == 2 else y
                assert abs(.8*ref + .2*g.gain(p, z) - g.gain(p, parent)) < 1e-10
            r = rng(7805, seed, k, j)
            seats = r.integers(2, size=N)
            scores = np.empty(N, np.int8)
            for i in range(2):
                keep = seats == i
                scores[keep] = g.sample(r, p[i], z[i], int(keep.sum()))[2]
            obs[s] = scores
        yield name, meta, obs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("seeds", type=int, nargs="*", choices=None, help="Default: all 96 seeds")
    args = parser.parse_args()
    g = None
    with np.load(ROOT/"counts.npz") as archive:
        data = dict(archive)
    for seed in args.seeds or SEEDS:
        assert seed in SEEDS
        mixed = seed >= 22600
        prefix = "bids_" if mixed else "dice_"
        if mixed and g is None:
            g = Bids()
            g.ref = go.public_reference(g)
        ix = np.flatnonzero(data[prefix+"seed"] == seed)
        src = bids(seed, g) if mixed else dice(seed)
        for k, (i, (name, meta, obs)) in enumerate(zip(ix, src, strict=True)):
            y = obs["direct"][:512]
            coins = (y > 0).sum() + rng(731912, seed, k).binomial((y == 0).sum(), .5)
            for label, x in compress(name, meta, obs, coins).items():
                expected = data[prefix+label][i]
                if label in ("params", "truth"):
                    np.testing.assert_allclose(x, expected, rtol=0, atol=1e-10)
                else:
                    np.testing.assert_array_equal(x, expected)
        print("Reproduced", seed, len(ix), "branches", flush=True)


if __name__ == "__main__":
    main()
