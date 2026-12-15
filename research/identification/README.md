# What the final update can hide

Run `python -B identification/check.py` from the research directory. The default
check uses only the Python standard library. It recomputes the live and frozen
bounds, the grouping and every reported diagnostic. It checks [branches.csv](branches.csv)
and [summary.csv](summary.csv) against the experiment tables and the compact
[dice inputs](dice_blocks.csv). No fresh games enter a live bound.

## Regenerate from policy archives

Use a scratch copy, the parent requirements and a C++14 compiler. If the dice
NPZs are absent, generate them with the two training scripts in [dice](../dice/README.md).
For the bidding plans, use the [bidding reproduction script](../bids/reproduce.py)
with an empty output directory. For example,

```sh
python -B bids/reproduce.py --work recheck_bids
python -B identification/check.py --archives --plans recheck_bids
```

The second command reconstructs all 144 dice input rows from the saved policies
and signed outcomes, checks them against the compact records, and verifies
attainment of the adverse gain in all 344 branches. The switches can be used
separately. Use `--root PATH` to read a different directory containing `dice/`
and `bids/`. Add `--write` only to regenerate the bundled outputs in a working
copy. With `--archives --write` the compact inputs are regenerated too.

## Interpretation

- Each branch fixes one challenge and its own induced endpoint. The key is
  `game,seed,method,fast`. The dice cohort `dice_initial` is separate from the
  follow-up `dice`. For dice, `fast` denotes a final replacement of 20% selected
  from the last observed block. In bidding it denotes a scheduled 25%.
  Slow replacement is 0.5%. The bidding groups `bids_results` and `bids_mixed`
  differ in the reference share, zero and 80% respectively.
- Dice inputs include the signed sums per block, the extra frozen sum, the
  challenge gain against each of nine individual snapshot pairs, and the
  attained minimum. Recursion reconstructs the exact pre-update gain.
  For bidding the last pre-update gain is in `blocks.csv`. The incoming gain
  is recovered by inversion of the mixture equation. Exact means tree evaluation
  to floating-point accuracy. Numeric comparisons use absolute tolerance 1e-9.
- `gain` is the true final gain. `rich` is the original history-based lower
  bound (retention for dice and plain bidding, reference for mixed bidding).
  `drift` and `ret` are the corresponding original comparators. `frozen`
  uses 32,768 extra games. Each alarm requires a strict increase above 0.03.
- If the pre-update gain `old` were known, the smallest compatible final gain
  would be `floor = (1-a)*old + a*b`, with `b = eta*reference_gain - (1-eta)*H`.
  Each replacement may use any legal policy outside the fixed reference share.
  In the archive check we construct a full-history best reply in each seat
  against the challenge, mix in the reference when required, and evaluate the
  resulting pair. This establishes attainability under this contract. Training
  the simulated networks to that extreme is not assumed. Known training
  restrictions or stronger logs could narrow the identified set.
- `critical_old` is the old score required to reach equality. `margin` is
  `floor - 0.03`. For `err01` and `err05` only the final replacement share
  varies by up to one or five percentage points, clipped to [0,1]. Take the
  smaller endpoint value with old score and reference share fixed. These are
  offline sensitivity diagnostics, with no extra live claims or tests.
- Among true positives missed by the original certificate, `unidentified`
  means the floor is at most 0.03. In `finite_miss` the floor exceeds 0.03.
  The latter group includes confidence penalties and possible estimator slack.
  Increasing the pre-update sample count can change an adaptive trajectory.
  The count has no causal interpretation. In these records no live alarm
  occurred outside the identified positives. That empirical observation need
  not hold for a random confidence bound in general. The summary also reports
  minimum absolute distances to 0.03 over all branches in each group.

