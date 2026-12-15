# Auditing a Learning Opponent After the Last Probe

Computational supplement for the public preprint. All interactions use synthetic, locally implemented two-player games. The experimental observation unit is a paired training seed. Each held-out challenge is evaluated on its own induced endpoint. In the main cohorts, a frozen test spends 32,768 additional games per challenge. The retest study in Appendix C pays for fresh access under a separate observation protocol.

## Quick replication

Use 64-bit Python 3.12 in an isolated environment with a C++14 compiler. The recorded environment was Python 3.12.14 on Windows with MinGW-w64 g++ 8.1.0. Put g++ on PATH or set CXX to its executable path. Run from the directory containing this file. Do not disable assertions.

```sh
python -m pip install -r requirements.txt
python -B reproduce.py
```

This checks the finite sums and published counts, runs the independent small-game response tests and checks the Goofspiel implementation and stored logs. It uses the included result tables. It does not retrain either cohort.

## Full replication from seeds

```sh
python -B reproduce.py --retrain
```

This copies inputs to a temporary directory and regenerates the samples, both dice tables, the public-data refits, all Goofspiel cohorts and the sensitivity checks. It compares re-created data and tables to the supplied references. No pre-trained models, simulators, external observations or GPU are required. The compact replication ZIP omits the generated dice policy archives. It includes the compact retest counts. All policy arrays can be regenerated from the supplied seeds. Allow at least 1 GB of temporary storage in addition to dependencies. Full training can take several minutes. Floating-point differences across libraries, compilers and CPUs can change subsequent trajectories. Byte equality of simulation tables is specific to the test environment.

## Appendix C replication

The quick command also checks all 344 original branches, the sharp endpoints on small rational games, and the extra-access study on 352 distinct branches. Use the following command to train all 96 extra seeds as well as the main experiments. Omit --retrain to skip retraining the main cohorts.

~~~sh
python -B reproduce.py --retrain --retest-training
~~~

Both training options require the compiler. The main cohort replay took about four minutes on the reference machine. The extra seeds are processed sequentially by default and can be split across calls to [regenerate.py](retest/regenerate.py). Offline labels are never inputs to live decisions. All error control assumes that the specified simulator and routing contract are executed faithfully.

## Map

- Table 1 uses [finite sums](submission/selection.py) with no simulation. [Cross-checks](submission/summary_checks.py) cover selections, terminal counts, repair lower bounds and shared-information sensitivity.
- Tables 2–3 and Appendix A use [Liar's Dice](dice/README.md). [Independent verifier](dice/independent/README.md) and [full-history solver](dice/evalgame/README.md) include the representation and numerical checks. The order of the two cohorts is intentional.
- Tables 2 and 4 and Appendix B use [Goofspiel](bids/README.md). The harder cohort has an extra 80% public reference contract. There are separate family guarantees for each setting, not one common experiment-wide confidence statement.
- Section 4 and Appendix C use [rational checks](submission/endpoints.py), [identification diagnostics](identification/README.md) and [retests on fresh seeds](retest/README.md). Table 5 varies the allowed routing error. Table 6 charges only new games used by each procedure. See [paired comparisons](retest/paired.csv) for the change of ranking with budget.
- Figure 1 plots the fast dice and bids_mixed entries with gain above .03 in [branches.csv](identification/branches.csv), sorted by the lower endpoint. Recreate Figure 1 via `python -B submission/figure.py`. The English plot uses DejaVu Sans. The optional Chinese plot uses Microsoft YaHei when installed. [Dependencies](requirements.txt) use the original package licenses. No third-party game source is bundled.
- The paper's Appendix D contains a separate theoretical extension for strategic search. No game experiment is presented as checking its worst-case rate. The simulations do not validate transfer of learned weights between games.
