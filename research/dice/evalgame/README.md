# Full-history Liar's Dice evaluator

This module solves two-player Liar's Dice with two dice in the first seat, one in the second, and six wild. Bid `b` in 1…18 denotes quantity `1+(b-1)//6` and face `1+(b-1)%6`. A call is action 0 and is legal only after at least one bid. Payoffs are row win probabilities. All values are numerical tree evaluations in binary64 arithmetic.

From the parent `dice` directory, run `python -B -m evalgame.test`. Requires Python, NumPy, SciPy for the tests, and a C++14 compiler named `g++` on PATH or supplied as `CXX`. First use compiles `dice.cpp` into a private process-local temporary directory. The library is removed on ordinary interpreter exit.

## Contracts

- `value(p,q)` computes the win probability for the fixed pair.
- `best(p,q)` returns `(max_x xAq, min_y pAy)`. The response has full recall.
- `gap(p,q)` is the first component minus the second.
- `br_pair(p,q)` returns one pure maximizing and one pure minimizing policy, against q and p respectively. They respond to the two input strategies, **not** to each other. Off-support histories use a legal call. Numerical ties take the lowest legal action.
- `best_mix(ps,qs,w)` and `gap_mix(ps,qs,w)` accept stacks of depth/last-bid policies. A hidden component index is sampled once per game with probabilities w. The responder does not see this index. Weighted sums of component gaps do not implement this operation.

The first four routines accept any combination of two policy representations. Behavioral tables of shape `(hands,19,19,19)` index own hand, number of previous bids, last bid (zero initially), and action. Legal states are checked for valid distributions, then normalized after promotion to double. Pure `uint8` tables of shape `(hands,262144)` index own hand and an 18-bit mask. Bid b sets bit b−1. Strict ordering of bids makes this a lossless representation of public history. The opposite seat's parity is unused. Own hands are sorted lexicographically. Row doubles have probability 1/36, distinct faces 2/36 and column faces 1/6.

## Recursion and tests

For fixed behavioral policies conditional on a fixed deal, the value depends only on depth and last bid and can be tabulated backwards. A pure table may depend on all earlier bids, so in that case we follow a tree yielding the exact value at each deal.

The response solver traverses the full public tree of 2^18 histories, retaining the unnormalized reach of every hidden opponent hand and, if present, snapshot. A reach is the prior times the product of the fixed opponent's earlier action probabilities. At a responder node, each own hand maximizes independently over legal calls and every larger bid. At an opponent node each outgoing branch multiplies its own reaches by the corresponding action probabilities, and branch values add. A call pays the responder if the responder calls an untrue bid or the opponent calls a true bid. At the root we average the resulting vector over the responder's private hand prior. No maximization sees an opposing roll or deployment index. The legal response class contains 3,538,944 information sets including forced calls, compared with 2,262 depth/last-bid/hand states for the neural policies.

`test.py` enumerates 216 ordered die rolls and solves six separate sparse realization-plan linear programs using SciPy HiGHS, two per opponent representation (behavioral, hidden mixture, pure). The support of the fixed behavioral strategies is restricted for these small LPs. All legal responses remain available. Other checks cover forced calls, wild faces, pure-table payoffs, random full-support policies, mixture consistency, and the realized gains of returned best responses.
