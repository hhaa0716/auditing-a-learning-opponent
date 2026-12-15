"""Reproduce all endpoint retest decisions from sufficient statistics, without training."""
import csv
import math
from pathlib import Path

import numpy as np
from scipy.stats import binom

ROOT = Path(__file__).resolve().parent
LOOKS = np.r_[0, 2**np.arange(5, 16)]
PREFIX = np.unique(np.r_[LOOKS, np.maximum(0, LOOKS-512)])
P = .515
LEVELS = {"family": .05/(352*9), "single": .01}
F = np.r_[0., 2.**(-np.arange(11))]
GAME = {"dice": (np.arange(9300, 9364), ["tuned", "counts", "em"]),
        "bids": (np.arange(22600, 22632), ["public", "raw", "fit3", "fit12", "robust"])}


def wealth(c, u, grad=False):
    """Log of the equally weighted mixture and, optionally, derivative in u."""
    loss, tie, win = np.moveaxis(c.astype(float, copy=False), -1, 0)[..., None]
    x = np.asarray(u)[..., None]
    assert (x > 0).all() and (x <= 1).all()
    half = 1-F + F*(.5/x)
    full = 1-F + F/x
    terms = loss*np.log(np.where(F < 1, 1-F, 1.)) + tie*np.log(half) + win*np.log(full)
    terms = np.where((F == 1) & (loss > 0), -np.inf, terms)
    peak = terms.max(-1, keepdims=True)
    weights = np.exp(terms-peak)
    log_e = peak[..., 0] + np.log(weights.mean(-1))
    if not grad:
        return log_e
    slopes = -(tie*.5/half + win/full)*F/(x*x)
    return log_e, (slopes*weights).sum(-1)/weights.sum(-1)


def projected(old, component, a, share=0., ref=0., v_min=0.):
    """Bounds using v as free coordinate. This geometry holds on the stored cohort."""
    A, B, z = 1-a, a*(1-share), P-a*share*ref
    # u=(z-Bv)/A is interior for each v in [0,1]. Convex tangents to log
    # evidence bound the infimum below, any feasible point bounds it above.
    assert np.all((0 < B) & (B < z) & (z < A))
    lo = np.broadcast_to(v_min, component.shape[:-1]).copy()
    hi = np.ones_like(lo, dtype=float)
    lower, upper = -np.inf, np.inf
    for _ in range(46):
        v = (hi+lo)/2
        e0, d0 = wealth(old, (z-B*v)/A, grad=True)
        e1, d1 = wealth(component, v, grad=True)
        slope = d1 - d0*B/A
        lower = np.maximum(lower, e0+e1+np.minimum(slope*(v_min-v), slope*(1-v)))
        upper = np.minimum(upper, e0+e1)
        lo = np.where(slope < 0, v, lo)
        hi = np.where(slope < 0, hi, v)
    assert np.all(upper >= lower-1e-7) and np.max(upper-lower) < 1e-6
    return lower-1e-8


def evidence(obs, mixed):
    """Only counts, public challenge metadata and the reported rate enter here."""
    a, H, g_R = obs["params"].T[:, :, None]
    r = (1+g_R)/2
    floor = (1 + (.8*g_R-.2*H if mixed else -H))/2
    old = obs["old"]
    index = np.searchsorted(PREFIX, LOOKS)
    extra = np.searchsorted(PREFIX, np.maximum(0, LOOKS-512))
    u = np.minimum(1., (P-a*floor)/(1-a))
    direct = wealth(obs["direct"][:, index], P)
    prior = np.logaddexp(0., wealth(old, u))-math.log(2)
    out = dict(direct=direct, direct_prior=direct+prior,
               new_only=projected(old, obs["candidate"], a),
               new_floor=projected(old, obs["candidate"], a, v_min=floor))
    base = out["new_only"]
    if mixed:
        base = out["strip"] = projected(old, obs["stripped"], a, .8, r)
        threshold = np.minimum(1., (P-.8*r)/.2)
        out["aggregate"] = wealth(obs["aggregate"][:, index], threshold)
    early = base[:, np.minimum(np.arange(len(LOOKS)), np.searchsorted(LOOKS, 512))]
    out["hybrid"] = early + wealth(obs["direct"][:, extra], P)
    if mixed:
        out["strip_then_aggregate"] = early + wealth(obs["aggregate"][:, extra], threshold)
    # This last rule uses a single binomial P value, not an e-process.
    out["exact_512"] = np.where(LOOKS == 512,
                                 -binom.logsf(obs["coin_wins"][:, None]-1, 512, P), -np.inf)
    return out


def load(game):
    with np.load(ROOT/"counts.npz", allow_pickle=False) as archive:
        obs = {k[len(game)+1:]: archive[k] for k in archive if k.startswith(game+"_")}
    seeds, methods = GAME[game]
    n = len(seeds)*len(methods)
    assert np.array_equal(obs.pop("seed"), np.repeat(seeds, len(methods)))
    assert np.array_equal(obs.pop("method"), np.tile(methods, len(seeds)))
    truth = obs.pop("truth")
    a, H, ref = obs["params"].T
    assert truth.shape == (n, 3)
    assert np.allclose((1-a)*truth[:, 0]+a*truth[:, 1], truth[:, 2], rtol=0, atol=1e-10)
    assert np.min(abs(truth[:, 2]-.03)) > 1e-9
    b = .8*ref-.2*H if game == "bids" else -H
    assert np.all(truth[:, 1] >= b-1e-10)
    if game == "dice":
        assert np.array_equal(a, np.where((obs["old"][:, 0, 2]-obs["old"][:, 0, 0])/8192 > .15,
                                          .20, .005))
    else:
        assert np.all(a == .25)
    for label, c in obs.items():
        if label in ("params", "coin_wins"):
            continue
        grid = [8192] if label == "old" else PREFIX if label in ("direct", "aggregate") else LOOKS
        assert c.shape == (n, len(grid), 3) and np.issubdtype(c.dtype, np.integer)
        assert np.all(c >= 0) and np.all(c.sum(-1) == grid) and np.all(np.diff(c, axis=1) >= 0)
    loss, tie, win = obs["direct"][:, np.searchsorted(PREFIX, 512)].T
    assert np.all((win <= obs["coin_wins"]) & (obs["coin_wins"] <= win+tie))
    return obs, truth[:, 2] > .03


def bootstrap(delta, pos, game):
    """Ratio of totals. Include every original seed, including zero-positive seeds."""
    seeds, methods = GAME[game]
    counts = np.column_stack([delta, pos]).reshape(len(seeds), len(methods), 2).sum(1)
    r = np.random.default_rng(np.random.SeedSequence((3132,)))
    sample = counts[r.integers(0, len(seeds), (20000, len(seeds)))].sum(1)
    sample = sample[sample[:, 1] > 0]
    lo, hi = np.quantile(sample[:, 0]/sample[:, 1], [.025, .975])
    return [len(sample), *[f"{100*v:.6f}" for v in (delta.sum()/pos.sum(), lo, hi)]]


def results():
    summary = [["game", "last_rate", "scope", "rule", "cap", "n", "positive", "tp", "fp", "total_extra", "mean_extra"]]
    paired = [["game", "last_rate", "scope", "rule", "control", "cap", "draws", "diff_pp", "lo_pp", "hi_pp"]]
    curves = grid_checks = 0
    margin = np.inf
    for game in GAME:
        obs, pos_all = load(game)
        a = obs["params"][:, 0]
        scores = evidence(obs, game == "bids")
        curves += len(pos_all)*len(scores)
        grid_checks += sum(np.isfinite(s).sum() for s in scores.values())
        for scope, alpha in LEVELS.items():
            cutoff = math.log(1/alpha)
            first = {}
            for name, s in scores.items():
                margin = min(margin, np.min(abs(s-cutoff)))
                first[name] = np.min(np.where(s > cutoff + 1e-7, LOOKS, 10**7), axis=1)
            for rate in sorted(set(a), reverse=True):
                mask = a == rate
                pos = mask & pos_all
                for cap in (128, 512, 2048, 32768):
                    hits = {}
                    for rule, when in first.items():
                        if rule == "exact_512" and cap != 512:
                            continue
                        hits[rule] = (when <= cap) & pos
                        expense = np.minimum(when[mask], cap)
                        summary.append([game, rate, scope, rule, cap, mask.sum(), pos.sum(),
                                        hits[rule].sum(), ((when <= cap) & mask & ~pos).sum(),
                                        expense.sum(), f"{expense.mean():.6f}"])
                    if rate < .1:
                        continue
                    pairs = [("new_only", b) for b in ("direct", "direct_prior", "exact_512") if b in hits]
                    if game == "bids":
                        pairs.extend([("strip", "aggregate"), ("strip", "new_only"),
                                      ("strip_then_aggregate", "aggregate"), ("strip", "direct")])
                    for rule, ctrl in pairs:
                        delta = hits[rule].astype(int)-hits[ctrl]
                        paired.append([game, rate, scope, rule, ctrl, cap, *bootstrap(delta, pos, game)])
    assert curves == 2592 and grid_checks == 27232 and margin > 1e-3
    print(f"{curves} curves, {grid_checks} grid values, minimum log-cutoff distance {margin:.7f}")
    return summary, paired


def main():
    for label, rows in zip(("summary", "paired"), results()):
        path = ROOT/f"{label}.csv"
        with path.open(encoding="utf-8", newline="") as f:
            observed = list(csv.reader(f))
        assert observed == [list(map(str, row)) for row in rows], f"Mismatch in {label}"
        print(label, len(rows)-1, "rows reproduced")


if __name__ == "__main__":
    main()
