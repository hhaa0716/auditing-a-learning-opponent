# Six-card hidden-bid Goofspiel

[中文说明](README.zh.md) · [Base design](DESIGN.md) · [Follow-up design](MIXED-DESIGN.md)

**Finding.** At fast replacement in the harder mixed cohort, 37 of 50 locked challenge branches truly exceeded gain .03. Ordinary retention certified zero. A trusted 80% reference share certified 11, including nine robust proposals. An independent endpoint test using 32,768 extra games per challenge certified 36. A post hoc comparison gave the same 11 using only the final block plus the reference contract. The fast improvement therefore depends on the additional assumption. In particular it cannot be attributed to a longer window.

## Reproduce

Run from this directory with Python 3.12.14, NumPy 2.5.5, SciPy 1.18.1 and PyTorch 2.9.1+cpu. The parent requirements file pins these dependencies. No network, pretrained weights or OpenSpiel installation is required at run time.

```sh
python -B reproduce.py
python -B reproduce.py --work fresh-replay
```

The first command checks the game tree, logged counts, all primary confidence bounds and neural training against explicit trajectories. The second also trains all twenty pairs from scratch, regenerates complete pilot histograms and floating-point plans, verifies every cross-evaluation against a separate enumeration and compares all CSV files byte for byte. Choose an empty output directory with about 120 MB free. Exact file identity is a check for the recorded software and CPU environment. Other builds can round differently. Each ten-seed pass took about one minute on one Intel Core i7-13650HX thread. The first cohort is in `results/` and the second in `mixed/`.

## Protocol

We independently implemented two-player imperfect-information Goofspiel, following the [OpenSpiel rule implementation](https://github.com/google-deepmind/open_spiel/blob/master/open_spiel/games/goofspiel/goofspiel.cc) and [parameter definitions](https://github.com/google-deepmind/open_spiel/blob/master/open_spiel/games/goofspiel/goofspiel.h). Settings correspond to six cards, descending points, imperfect information and win/loss returns. A tied bid discards the public prize. The only feedback on the other bid is who won the round or that it was tied. The forced sixth action is included in the terminal result. The agent never reads the other hand.

The public game has 720² terminal histories, 17,241 nonforced information sets per player and 29,856 last-decision sequences. For sequence realizations x and y, each compatible permutation pair has probability x[j] y[k]. Sampling a fresh pair by inverse CDF thus has the same law as playing a complete independent game from the root. Only the simulator and offline auditor access both hidden sequences. The online learner gets its own bid history, relative outcomes and final signed score. Pilot inference uses a coarsening, its own sequence up through the fifth bid and the final sign. The public tree is known and fully enumerable. This removes any claim of scalability to games with intractable public trees.

Each seat has 9,350 trainable parameters. Inputs are the six remaining-card bits, total score difference divided by 21, last relative outcome and normalized depth. Three 64-unit tanh layers feed six masked logits. The 1,559 distinct network inputs are a compression. Best-response audits retain full recall. Each batch uses one Adam step at .0015 to maximize the logged terminal sign times the sum of own decision log probabilities plus .008 times summed entropy, averaged over that seat's own games. The loss uses the previous deployment's actual trajectories. Under mixtures it is a replay objective. The neural learner is a small test system.

For seeds 22400–22409 the mean gap after the pilot was .999721. After observing saturation, we fixed the second design before training seeds 22500–22509. In that cohort each initial plan and every replacement, including warmup and exploration, is .8 R + .2 network in realization space. The public symmetric reference R is the linear average of 2,000 simultaneous CFR+ steps from zero regret. Its full-tree gap is .00860343. No accuracy assumption is used. The mixed cohort's mean post-pilot gap is .183655. These are separate cohorts with separate confidence budgets.

All proposals are locked after 12 uniform pilot blocks. `public` responds to a uniform opponent, `raw` to the importance estimate 360 times signed counts divided by the seat's pilot total, `fit3` and `fit12` to 32-step EM fits, and `robust` to the full fit with .18 adversarial weight and 160 simultaneous CFR+ iterations with linear averaging. EM starts uniform, allocates each signed observation proportionally to hidden reach times the public compatibility kernel, propagates counts to parent actions, normalizes locally and uses uniform play at empty information sets. Pooling encounter data can target a mixture across training time. No convergence assumption enters coverage.

At each speed, clone both networks and Adam states into five proposal branches and a uniform control. Streams are paired across branches. Select the probing seat by independent fair coins. A binomial draw counts seats within a batch, and episodes are generated in seat order since no updates occur within a block. After every live block, including the last, fit on actual incumbent records and mix each replacement into deployment at rate a. No per-action remixture is used. Frozen tests have separate streams. The uniform-control comparison evaluates the same fixed challenge against the endpoint induced by uniform probing. The exercise tests a responding learner, without assuming its response helps either side.

| Cost per seed | Root games |
|---|---:|
| Warmup, 96 × 8,192 | 786,432 |
| Shared pilot, 12 × 8,192 | 98,304 |
| Two rates × six branches × eight blocks × 8,192 | 786,432 |
| Two rates × five frozen checks × 32,768 | 327,680 |
| Total | 1,998,848 |

One selected challenge requires 163,840 games for discovery plus live validation and 196,608 if frozen testing is added. A full twenty-seed pass costs 39,976,960 simulated games. Computationally expensive public-tree work is separate from this count.

## What the tables show

All rows below use 50 challenge branches clustered within ten independent seeds. Truth is the count of exact floating-point gains above .03. Generic bounds use 2(1−ρ), where ρ=(1−a)^(9−h) is the share of block h retained at the endpoint. Flat uses equal weights and Opt a nonnegative taper minimizing drift plus a Hoeffding radius. Last and Ret use residual floor −H for the final block and threshold-tuned weights, respectively. Ref uses .8 times the exact gain against R minus .2H, conditional on an enforceable share in all replacements. Test uses independent frozen data.

| Cohort | a | Truth | Flat | Opt | Last | Ret | Ref | Test |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Neural | .005 | 50 | 40 | 43 | 40 | 45 | – | 50 |
| Neural | .25 | 50 | 0 | 40 | 40 | 40 | – | 50 |
| Mixed | .005 | 43 | 31 | 38 | 34 | 40 | 41 | 41 |
| Mixed | .25 | 37 | 0 | 0 | 0 | 0 | 11 | 36 |

We allocate .05/500 per limit for pure networks and .05/600 for mixed deployments. None of the 1,100 valid lower limits exceeded its target in the observed runs. The invalid pooled diagnostic exceeded truth twice for pure networks and 23 times for mixed networks. All three false threshold crossings were in fast mixed play. These observed frequencies do not estimate a universal coverage level. At fast replacement, the absolute gain difference from the uniform control averaged .0322 in the mixed cohort. The signed paired difference averaged −.0122 with sample SD .0098 across ten seed means. Of 50 paired branches, 26 declined.

`mixed/sensitivity.csv` recomputes nine bounds on the same mixed logs with .05/900 per bound. This is an explicitly post hoc stress test. Given the same public reference share at both endpoints, the generic drift can be reduced to .4(1−ρ). If the challenge's maximum over all deployments is J, the exact public width gives .2(J+H)(1−ρ). Both optimized generic bounds certified 41 slow and zero fast branches. Last-block Ref certified 34 slow and 11 fast. Weighted Ref certified 41 slow and 11 fast. In fast play the reference weights use the final two blocks for the robust proposal and one for all others.

## Files and checks

* `game.py` enumerates histories and implements sequence flow, terminal sampling, inference, CFR+ and exact best responses. `run.py` implements neural training, paired validation and all primary bounds.
* `blocks.csv` stores signed counts by seat and block, empirical means and exact gains, including control branches. `cross.csv` contains all six-by-six endpoint cross-evaluations. `live.csv` includes frozen counts, guarantees and exact truth. `summary.csv` aggregates by rate and proposal.
* `summary.py` and `sensitivity.py` rebuild descriptive and post hoc tables. `mixed/maxgain.csv` supplies public upper extrema J. The full replay regenerates these from plans.
* `audit.py` reconstructs private histories independently, checks 384 pure three-card policies and recomputes taper weights using a closed-form active-set equation. With saved plans it independently re-evaluates all endpoint gains, gaps and challenge gaps. `audit.json` records the two-pass verification and hashes.
* `training_check.py` compares aggregated neural updates against direct logged hands on 1,536 mixed games, including 7,680 decisions. The maximum gradient discrepancy was below 2×10⁻⁸. See `training_check.json`.

A missed threshold supplies no safety guarantee. The study transfers an evaluation procedure to a distinct game. It does not assess zero-shot policy transfer, deep policy scaling or unobserved violations of the retention contract.
