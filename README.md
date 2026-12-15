# Auditing a Learning Opponent After the Last Probe

[Read the paper](paper-en.pdf) · [中文论文](paper-zh.pdf) · [中文说明](README.zh.md) · [Replication guide](research/README.md) · [Release files](https://github.com/hhaa0716/auditing-a-learning-opponent/releases/tag/v1.0)

A challenger plays an agent. The agent trains on those games, including the last one. **What can the challenger still certify about the policy that will actually be deployed?**

This repository contains the v1.0 preprint, its Chinese translation, shared LaTeX sources and reproducible experiments in Liar’s Dice and imperfect-information Goofspiel.

## Results at a glance

- **One deadline, many possible logs.** A truthful record of policy changes can depend on the evaluation outcomes. Theorems 1 and 2 quantify the statistical cost of this feedback and separate point estimation from honest lower bounds.
- **An unobserved final update.** Proposition 3 transports past evidence under whole-game policy retention. Theorem 4 characterizes the interval of possible final gains and the extra statistical error in estimating or certifying them.
- **Which misses can better historical estimates resolve?** In fast mixed Goofspiel, 37 challenges exceeded the target. Historical certificates detected 11. With the previous gain known exactly, 16 compatible intervals lie entirely above threshold. Testing frozen releases with additional games detected 36. This diagnostic allows any legal residual policy under the reported mixture contract.

An alarm concerns one locked challenge. Silence cannot certify equilibrium. Appendix C separates paid access to a frozen release from the main historical-data protocol.

## Find a result

| Material | Where to look |
|---|---|
| Main results and experiments | Pages 1–8 of either PDF |
| Reproduce the paper | [Instructions](research/README.md) and [environment](research/requirements.txt) |
| Reproduce Figure 1 | [Branch data](research/identification/branches.csv) and [plot script](research/submission/figure.py) |
| Check the final-update analysis | [Identification](research/identification/README.md) and [paid retests](research/retest/README.md) |
| Build both PDFs | [LaTeX instructions](research/submission/BUILD.md) |

For a quick check, use Python 3.12, the pinned packages and a C++14 compiler. Run in a fresh virtual environment from the repository root.

~~~sh
python -m pip install -r research/requirements.txt
python -B research/reproduce.py
~~~

The [release](https://github.com/hhaa0716/auditing-a-learning-opponent/releases/tag/v1.0) provides both PDFs, a compact replication archive and SHA-256 checksums. The compact archive has its own root directory layout. Follow the README inside it.

This is a research preprint. Appendix E describes resources, limitations of computational verification and AI assistance.
