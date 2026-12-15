# Independent audit of asymmetric Liar's Dice

From this directory, run

```sh
python -B audit.py --jobs 3
```

The default is one worker. A 64-bit Python 3 interpreter, NumPy and a C++14 compiler are required. Set `CXX` to a compiler executable if `g++` is unavailable. On Windows, use a matching 64-bit MinGW-w64 toolchain. Leave Python assertions enabled. A verified run used Python 3.12.14, NumPy 2.5.5 and MinGW-w64 GCC 8.1.0 on Windows. The source also includes Linux and macOS build options. These two platforms have not been tested here.

Paths are relative to the script. Keep `../raw/`, `../followup/`, `../results.csv` and `../followup.csv` in place. The driver builds a shared library in a temporary directory, releases it when the worker processes exit and prints results to standard output. It leaves the input files untouched. No PyTorch installation is needed.

## What is reproduced

- The check covers all 24 pilot-study seeds and 32 follow-up seeds. It compares every field in the two CSV tables by seed and proposal, with absolute tolerance `1e-9`. Missing, extra or duplicate rows fail the check. The archive checks include proposal digests, cloned initial policies, update triggers and whole-hand mixture weights.
- The C++ evaluator builds a public-history tree over all subsets of the 18 possible bids. It propagates the reach of each hidden opponent hand and snapshot, then sweeps backward to maximize over legal decisions after summing out hidden types. It obtains fixed-policy gains separately. All 200 endpoint gaps include the uniform interventions.
- The Python driver reconstructs the count and eight-step EM models using only each follow-up archive's public `obs` field. For each saved response pair it compares the value against the reconstructed model with a fresh full-history best-response optimum. Multiple maximizing action tables may exist.
- The script recomputes all four live suffixes, their protected mean events and the extra 32,768-hand frozen test. It checks simultaneous coverage for the archived outcomes. The initial and follow-up families use separate risk budgets of .05 over 240 and 480 events respectively. It also reports paired, descriptive 95% bootstrap intervals for two differences on the common uniform intervention, using 20,000 resamples of 32 seeds.

The scripts do not import the training modules or the primary evaluator and do not retrain policies. Archive digests check internal consistency. They cannot establish when a policy was locked. This audit checks the released records and the independently recomputed numerical results.

## Reading the output

See [reference output](reference.txt). Counts use the strict threshold .03. The column `eligible` counts true endpoint gains above threshold. The other columns count passing lower bounds. The labels `H1`, `exact` and `lastH` denote the generic residual floor, the exact challenge-gap floor with suffix selection, and the exact challenge-gap floor on the final block. The `frozen` test spends extra samples. `Pooled` ignores changes in the deployment and serves as a diagnostic. The last few digits of floating-point errors may vary by compiler and platform.
