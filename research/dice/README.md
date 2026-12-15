# Auditing a learning opponent in Liar's Dice

The target is signed gain **after** the eighth update. The deployment can change both its neural proposal and its actual replacement fraction after seeing each probe batch. Read [the neural-only protocol](protocol.md) and [the follow-up](followup.md) in chronological order. The latter was designed after the first experiment failed to exercise the higher update rate. Protocols are local notes, not registrations.

## Reproduce

Use Python 3.12, the pinned parent requirements and a 64-bit C++14 compiler. Put g++ on PATH or set CXX to the compiler executable. Run the following from this directory **in a working copy**. Regeneration uses fixed filenames. The light supplement omits the generated NPZs and retains all seeds and CSV results.

```sh
python -B -m evalgame.test
python -B train.py
python -B respond.py
python -B score.py
python -B score.py --followup
python -B summarize.py
python -B independent/audit.py --jobs 3
```

The two training scripts accept optional integer seed arguments. For the full checks, generate both complete ranges 9100–9123 and 9200–9231. Each seed is single-threaded. Multiple seeds may run in parallel. Rebuilding a complete run takes minutes on a laptop CPU. Reserve 1 GB of scratch space in addition to the Python environment.

- [Training](train.py) defines the asymmetric game, masked networks, reward-weighted replay and the first counterfactual forks. [Follow-up](respond.py) estimates public counts and a latent-roll model from the same pilot, then calls a best-response solver **on the fits**. It locks the resulting policies before starting validation.
- [Offline scoring](score.py) is the first stage that requires the sealed deployment to compute gain. It exports [initial results](results.csv) and [follow-up results](followup.csv). [Numerical checks](independent/README.md) use a second evaluator and a separate fit reconstruction. See also the [solver](evalgame/README.md) and [paired contrasts](summarize.py).
- In both CSVs each row is one proposal on a single seed. Columns G and delta are terminal gain and full exploitability for its own endpoint. G_uniform and G_method are that same challenge evaluated at a different endpoint. H is the unrestricted challenge gap. fast counts large updates. last_a is the final rate. avg averages the eight actual pre-update gains. sample and frozen_score are empirical signed means.
- drift subtracts the sum of 2a on the suffix, average uses the mean cumulative drift bound. free uses residual floor −1, exact uses −H. These are lower limits, not estimates of the exact gain. k_ records selected suffix lengths and last_ restricts to one block. pooled ignores drift, so it is only a diagnostic. fresh consumes additional games. Compare each limit strictly to .03.
- Archives in raw/ and followup/ have a digest of the proposals in commit. Per-fork keys are p,q (challenges), x,y (nine hidden snapshots), a (eight fractions), w (final weights), S (fresh seat assignments), Y (signed returns), and holdout (frozen independent test for actual proposals). The initial pilot has signed observations by block. Follow-up obs holds probe seat, own hand index, row win bit and 19 public action slots padded by −1. The row win bit is recoverable from either seat's return. All arrays are numerical or fixed-format strings.

## Scope

Both groups run controlled simulators with small neural policies. A response oracle can use all 18 public bids and may be more expensive than the learned networks. The high and low rates are an explicit service behavior. Neither the frozen comparator nor offline evaluation is part of the 65,536 live games for a challenge. Reuse is only across statistical bounds applied to one locked challenge. Training goals differ by game and no cross-game policy transfer is assumed.
