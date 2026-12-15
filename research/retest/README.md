# One additional test at a locked endpoint

This appendix changes the access assumption. A server can freeze the final deployment, run fresh games against it or a named component, and return the terminal score. This benchmark measures the incremental cost of this extra access. The main history-only theorems do not use it.

## Reproduction

Run from the parent research directory with Python 3.12 and assertions enabled.

~~~sh
python -B retest/verify.py
python -B retest/regenerate.py 9300 22600
python -B retest/regenerate.py
~~~

The first command uses only NumPy and SciPy from the parent requirements. It checks every archived count, recomputes 2,592 decision curves on 27,232 grid entries and compares every row of the two output tables. The next commands retrain one seed per game or all 96 seeds using CPU PyTorch, the C++14 evaluator and the parent game code. Supply any list of study seeds to split the full run. Retraining uses temporary files, requires the same compiler setup as the parent experiment and compares every count exactly. Scores computed by full-tree enumeration use absolute tolerance 1e-10. Random streams and floating-point arithmetic can depend on package and platform versions.

## Design and limits

The design was written locally after exploratory replays and before generating these seeds. It was not externally preregistered. These are new seeds in the same games, using the parent training procedures. Each of the 352 branches has a separate post-update target. Methods of testing that branch share its historical data and endpoint. Challenges trained on one seed can induce different endpoints. We never transfer a label between them.

* Dice uses 64 seeds 9300 through 9363 and the three non-control proposals in `dice/respond.py`. The eighth training block sets the last replacement fraction to 0.20 if the block's signed mean exceeds 0.15 and to 0.005 otherwise. The first group is selected by data and contains 83 positive cases out of 83. It supplies no conditional false-alarm estimate. The second group has 30 positives out of 109.
* Mixed Goofspiel uses 32 seeds 22600 through 22631 and five non-control proposals from `bids/run.py`. Replacement is 0.25 throughout. Every snapshot uses a common 80% public reference. Of 160 endpoints, 125 exceed the threshold.
* Each procedure has the last 8,192 pre-update games available. The simulator terminates learning before any post-update games. It draws a fresh fair seat in every new game. Dice uses simulated actions and private rolls. Goofspiel samples independent terminal histories from the distribution of the two realization plans. Neither decision rule reads a private plan. Component tests require a worker that can execute the chosen policy distribution accurately. Residual tests also require an exact reference score and a verifiable reference share.
* The full comparison generates 32,768 new games per stream, two streams for each dice endpoint and four for each bidding endpoint, totaling 33,554,432 new games. Competing tests on the same stream use the same prefixes. Auxiliary training controls and the original dice trainer's separate holdout are excluded from these streams. Cost columns count only extra games that the named test uses up to its first alert or the cap. They exclude training, historical data, offline labels, unused simulated prefixes, and compute time.

## Scores and test rules

Let X be 0, 1/2 or 1 for a loss, draw or win, with mean (1+g)/2. A positive endpoint has g > 0.03. Write t = 0.515. The mixture uses 12 equal weights,

$$
E_n(u)=\frac1{12}\sum_{f\in\{0,1,2^{-1},\ldots,2^{-10}\}}
\prod_{i=1}^n (1-f+f X_i/u).
$$

Use the right limit at zero. Given a conditional mean at most u this is a nonnegative supermartingale. The old block is evaluated at its full fixed length. If stored by seat, its product statistic is invariant to reordering.

For rate a, reference share h within the new component, and reference mean r, combine a fixed old block and fresh games against the remaining part through

$$
\inf\{E_{\rm old}(u)E_n(v):0\le u\le 1,\ v_{\min}\le v\le1,\
(1-a)u+ah r+a(1-h)v\le t\}.
$$

On a null branch the true pair is feasible. Given the history and commitment, Ville's inequality at this pair bounds the chance of an erroneous crossing by at most alpha times the true old factor. Averaging over the old block gives alpha even when a depends on that block. This argument controls the joint error event across histories and does not give conditional validity inside a selected rate subgroup. The routine minimizes log evidence on the tight budget line. Convexity follows from the convexity of log(c+d/u) for nonnegative c,d and the increasing convex log-sum-exp function. It uses supporting tangents, checks the difference between a feasible upper and a tangent lower estimate below 1e-6, and subtracts 1e-8 from the latter. The computation uses ordinary floating point. These checks do not formally certify all rounding operations.

Rule | Additional games and evidence
---|---
direct | Whole endpoint, E(t).
direct_prior | Whole endpoint times the average of 1 and the old E at min(1, (t-a(1+b)/2)/(1-a)). Here b is the public lower bound on the signed score of a new snapshot. Under the null this argument bounds the old mean above, so monotonicity gives the same error control.
new_only | Newest snapshot, h=0 and v_min=0.
new_floor | Same stream with v_min=(1+b)/2. The value b is -H for dice and 0.8 times the public signed score minus 0.2H for Goofspiel.
strip | Goofspiel newest non-reference policy, h=0.8 and v_min=0.
aggregate | Goofspiel installed non-reference mixture in its actual weights, E at min(1,(t-0.8r)/0.2), positive for every stored branch.
hybrid | First 512 games of new_only (dice) or strip (bidding), then multiply by fresh direct evidence.
strip_then_aggregate | First 512 games of strip, then multiply by fresh aggregate evidence on a separate stream.
exact_512 | Single one-sided binomial upper tail at t after 512 whole-endpoint games, independently converting ties by fair coins. The test only sees this one look.

For the hybrid rules, at the true feasible pair the continuation is an independent nonnegative supermartingale under the null. All rates quoted as family results use alpha = 0.05/(352 times 9), keeping nine slots per branch including unused slots. No independence among procedures or branches is assumed. The checks are at zero and powers of two from 32 through 32,768 without restarting. Log evidence (or negative log P value at the fixed look) must exceed log(1/alpha) by more than 1e-7. The family covers this additional cohort only. A separate 1% single-test calculation is illustrative and confers no family guarantee.

## Outputs

* `counts.npz` stores one row per seed and method in each game. The public parameters are a, H, reference signed score. Offline truth stores old, replacement and final signed scores and is removed before testing. Ordered counts are losses, draws and wins. The old stream has one full block. Direct and aggregate include the extra prefixes required after a switch at 512. Candidate and stripped use the primary grid. The coin field gives whole-endpoint wins after tie randomization at 512.
* `summary.csv` records true positives, false positives and total and average extra games across all branches in each group. A zero cost corresponds to a decision from old data and the commitment alone.
* `paired.csv` reports differences in detections per positive, in percentage points. The 2.5% and 97.5% quantiles use 20,000 paired bootstrap draws of whole training seeds, retaining all branches together and keeping seeds with no positives in the resampling population. Values are descriptive within these games. They do not establish universal superiority, conditional calibration, or transfer to new games. Failure to detect remains inconclusive.

