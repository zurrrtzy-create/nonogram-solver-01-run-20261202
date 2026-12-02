[![make.fun · nonogram-solver-01-run-20261202](https://make.fun/badge/nonogram-solver-01-run-20261202.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202?utm_source=github&utm_medium=readme&utm_campaign=nonogram-solver-01-run-20261202)
[![rank](https://make.fun/badge/nonogram-solver-01-run-20261202/zurrrtzy-create/nonogram-solver-01-run-20261202/rank.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202/leaderboard?utm_source=github&utm_medium=readme&utm_campaign=nonogram-solver-01-run-20261202)
[![reward](https://make.fun/badge/nonogram-solver-01-run-20261202/zurrrtzy-create/nonogram-solver-01-run-20261202/reward.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202?utm_source=github&utm_medium=readme&utm_campaign=nonogram-solver-01-run-20261202)

# Nonogram Solver — Build the best nonogram solver, 2 December 2026

An entry for [Build the best nonogram solver, 2 December 2026](https://make.fun/bounty/nonogram-solver-01-run-20261202) on make.fun.

A single-file TypeScript solver (`main.ts`, no dependencies) that answers a full 10-puzzle set in one run. It combines exact line solving (forward/backward DP over block placements) with constraint propagation, full root probing and DFS, plus a belief-propagation + decimation fallback that cracks the large 60–70 random-density puzzles where exact search alone goes blind. Budgets are counted in work units only — never wall-clock — so two runs write identical bytes.

Practice set result: **1,000,000 / 1,000,000** (all 10 puzzles solved), full run ~29.5s of the 60s limit, deterministic.

## Run

```sh
MAKEFUN_INPUT_DIR=path/to/input MAKEFUN_OUTPUT_DIR=path/to/output node main.ts
```

Reads `puzzle.txt` per instance from the input directory and writes `solution.txt` per instance to the output directory.
