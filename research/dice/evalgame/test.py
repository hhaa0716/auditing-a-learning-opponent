"""Independent checks for evalgame. Run: python -B -m evalgame.test"""
import itertools
import numpy as np
from scipy.optimize import linprog
from scipy.sparse import coo_matrix
from . import best, best_mix, br_pair, gap, gap_mix, value

hands = list(itertools.combinations_with_replacement(range(1, 7), 2))
deals = list(itertools.product(range(1, 7), repeat=3))


def check(x, y, tol=2e-11):
    if not np.allclose(x, y, rtol=0, atol=tol):
        raise AssertionError((x, y))


def generate(seat, rng, first=1):
    z = np.zeros(((21, 6)[seat], 19, 19, 19))
    for d in range(seat, 19, 2):
        for b in ([0] if not d else range(d, 19)):
            moves = ([0] if d else []) + list(range(max(b+1, first), 19))
            z[:, d, b, moves] = rng.dirichlet(np.ones(len(moves)), len(z))
    return z


def legal(hist):
    return ([0] + list(range(hist[-1]+1, 19))) if hist else list(range(1, 19))


def truth(roll, bid):
    claim = [(k, f) for k in range(1, 4) for f in range(1, 7)][bid-1]
    return sum(x in {6, claim[1]} for x in roll) >= claim[0]


def exact_reference(profiles, weights, responder=None):
    """Expand ordered chance rolls. If optimizing, form realization-plan LP.

    A variable describes an entire own sequence up through an action.
    Coefficients sum fixed-opponent reaches over all hidden deals AND snapshots.
    The LP never observes the deal (except own hand) or snapshot. A profile
    with small support keeps the LP small; the responder is unrestricted.
    """
    groups, obj, coeff = {}, [], []
    rhs = []
    total = 0.

    def walk(hist, parent, mass):
        nonlocal total
        d = len(hist)
        mover = d % 2
        actions = legal(hist)
        if mover == responder:
            iset = (hand[mover], hist)
            if iset not in groups:
                start = len(obj)
                idx = list(range(start, start+len(actions)))
                obj.extend([0.]*len(idx))
                groups[iset] = idx, parent
                for i in idx:
                    coeff.append((len(rhs), i, 1.))
                if parent is not None:
                    coeff.append((len(rhs), parent, -1.))
                rhs.append(float(parent is None))
            idx, prev = groups[iset]
            assert prev == parent
            children = [(a, k, mass) for a, k in zip(actions, idx)]
        elif profile[mover].ndim == 2:
            mask = sum(2**(bid-1) for bid in hist)
            action = int(profile[mover][hand[mover], mask])
            assert action in actions
            children = [(action, parent, mass)]
        else:
            probs = profile[mover][hand[mover], d, hist[-1] if d else 0]
            children = [(a, parent, mass*probs[a]) for a in actions if probs[a] > 0]
        for a, k, prob in children:
            if a:
                walk(hist+(a,), k, prob)
            else:
                row_win = (truth(roll, hist[-1]) == (mover == 1))
                if responder is None:
                    total += prob*row_win
                else:
                    obj[k] += prob*row_win

    for profile, w in zip(profiles, weights):
        for roll in deals:
            hand = (hands.index(tuple(sorted(roll[:2]))), roll[2]-1)
            walk((), None, float(w)/216)
    if responder is None:
        return total
    row, col, val = zip(*coeff)
    matrix = coo_matrix((val, (row, col)), shape=(len(rhs), len(obj)))
    sign = 1 if responder == 1 else -1
    out = linprog(sign*np.array(obj), A_eq=matrix, b_eq=rhs, method="highs",
                  options={"dual_feasibility_tolerance": 1e-10})
    if not out.success:
        raise RuntimeError(out.message)
    return sign*out.fun


def run():
    rng = np.random.default_rng(6598)
    # Last bid is quantity three, face six. Only three wilds win.
    p, q = generate(0, rng), generate(1, rng)
    p[:, 0, 0] = np.eye(19)[18]
    q[:, 1, 1:] = np.eye(19)[0]
    check(value(p, q), 1/216)
    check(best(p, q), [1, 1/216])
    check(gap(p, q), 215/216)
    p[:, 0, 0] = np.eye(19)[17]
    check(value(p, q), 1/27)
    # Independently enumerate fixed-strategy values; for each seat solve a
    # full-history realization-plan LP versus sparse, heterogeneous opponents.
    profiles = [(generate(0, rng, 15), generate(1, rng, 15)) for _ in range(2)]
    w = [.37, .63]
    for pair in profiles:
        check(value(*pair), exact_reference([pair], [1]))
    for seat in (0, 1):
        check(best(*profiles[0])[seat], exact_reference([profiles[0]], [1], seat))
        check(best_mix(*zip(*profiles), w)[seat], exact_reference(profiles, w, seat))
    # Pure history-indexed replies, scored by independent path enumeration.
    p, q = profiles[0]
    x, y = br_pair(p, q)
    check([value(x, q), value(p, y)], best(p, q))
    for pair in [(x, y), (x, q), (p, y)]:
        check(value(*pair), exact_reference([pair], [1]))
        u, v = br_pair(*pair)
        check([value(u, pair[1]), value(pair[0], v)], best(*pair))
    # Against a pure fixed policy, the unrestricted LP still applies.
    for seat in (0, 1):
        check(best(x, y)[seat], exact_reference([(x, y)], [1], seat))
    # Full-support sanity checks for the unrestricted tree.
    profiles = [(generate(0, rng), generate(1, rng)) for _ in range(3)]
    ps, qs = zip(*profiles)
    for p, q in profiles:
        hi, lo = best(p, q)
        x, y = br_pair(p, q)
        check([hi, lo], [value(x, q), value(p, y)])
        check([hi, lo], best_mix([p], [q], [1]))
        check([hi, lo], best_mix([p, p], [q, q], [.38, .62]))
        assert 0 <= lo <= value(p, q) <= hi <= 1
    w = rng.dirichlet(np.ones(3))
    total_gap = gap_mix(ps, qs, w)
    assert 0 <= total_gap <= w @ [gap(*pair) for pair in profiles] + 2e-11
    check(total_gap, gap_mix(ps[::-1], qs[::-1], w[::-1]))
    print("PASS: forced calls, wilds, ordered-roll enumeration, six independent LPs,")
    print("      full-support pure/mixed consistency, best-response tables and bounds.")


if __name__ == "__main__":
    run()
