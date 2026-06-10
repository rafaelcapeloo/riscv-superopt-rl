# RISC-V ReLU Superoptimization via Deep Reinforcement Learning

Reproducible code for the undergraduate thesis *"Optimization of RISC-V Assembly Code via
Deep Reinforcement Learning: An Approach to Code-Size Reduction in TinyML Applications"*
(Federal University of Ceará).

It studies the size-oriented superoptimization of the **ReLU** microkernel for the
**RISC-V RV32IMC** architecture, with correctness established by **exhaustive verification
over all 2³² inputs**.

## Main result (precondition-dependent code-size frontier)

| Setting | Min. proven-correct ReLU |
|---|---|
| No assumption (context-independent) | **8 bytes** (matches GCC `-Os`, beats Clang's 10) |
| Scratch register `a1 < 0` — *any* negative value (complement form) | **6 bytes**, correct over all 2³² |
| Input domain excludes `INT_MIN` (int8/int16) | **6 bytes** |

The register precondition is exact (`baselines/precondition_sweep.py`): the xor-form
kernel's mask depends on the initial `a1` only through its sign bit, so all 2³¹ negative
initializations behave identically (exhaustively re-proven at `-1`, `-2`, `-123456789`,
`INT_MIN`); a 29-value sweep finds a proven 6-byte program for **every negative** `a1` and
**none** (not even probe-correct) for zero or positive `a1`. The sub-form variant works
only at exactly `a1 = -1` (since `-1 - x = ~x`).

A naive 6-byte sequence (`c.sub a1,a0; c.srai a1,31; c.and a0,a1`, with `a1=0`) is correct
for 4,294,967,295 inputs but **wrong at `INT_MIN`** — a reward-hacking artifact caught only
by exhaustive verification.

## Layout

| Path | Content |
|---|---|
| `src/isa.py` | RV32IMC/RVC instruction encodings + semantics (validated vs. Capstone) |
| `src/emulator.py` | Unicorn Engine wrapper (RV32 execution) |
| `src/verify.py` | exhaustive (2³²) verifier, parallelized |
| `src/search.py` | exhaustive-search oracle (superoptimizer) |
| `src/env.py` | Gymnasium environment (the MDP) |
| `src/train.py` | PPO training (Stable-Baselines3) |
| `src/figures.py` | thesis figures |
| `baselines/` | C source, compiler baselines, reward-hacking & precondition studies |
| `results/` | numerical results (JSON) and training logs |

## Setup & run

```bash
bash scripts/setup_env.sh                 # Miniforge env "tcc" (Python 3.12 + stack)
PY=~/miniforge3/envs/tcc/bin/python
$PY scripts/check_encodings.py            # validate instruction encodings
$PY src/search.py                         # exhaustive optimum (ground truth)
$PY baselines/precondition_study.py       # 6-byte-under-precondition proofs
$PY baselines/precondition_sweep.py       # exact characterization: a1 < 0 (sweep + proofs)
$PY baselines/measure_baselines.py        # GCC/Clang baselines
bash scripts/train_sweep.sh               # PPO sweep (unconditional + precondition)
$PY src/figures.py                        # regenerate figures
```

Requires a Linux host; the compiler baselines use `riscv64-linux-gnu-gcc` and the
conda-provided Clang (RISC-V backend). All correctness claims are reproduced by the
verification scripts above.
