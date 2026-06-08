#!/usr/bin/env bash
# Varredura PPO (sequencial -> seguro em memória) cobrindo a fronteira condicional:
#   uncond  : a1=0 (sem pré-condição)  -> ótimo esperado = 8 bytes
#   prec    : a1=-1 (pré-condição)     -> ótimo esperado = 6 bytes
set -e
cd /home/capelo/Documents/riscv-superopt-rl
PY=/home/capelo/miniforge3/envs/tcc/bin/python
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
for s in 0 1 2; do
  echo "============ UNCOND (a1=0) seed $s ============"
  $PY -u src/train.py --timesteps 800000 --n-envs 8 --max-len 6 --seed "$s" --tag "uncond_s$s" --a1-init=0
done
for s in 0 1 2; do
  echo "============ PREC (a1=-1) seed $s ============"
  $PY -u src/train.py --timesteps 800000 --n-envs 8 --max-len 6 --seed "$s" --tag "prec_s$s" --a1-init=-1
done
echo "============ SWEEP CONCLUIDO ============"
