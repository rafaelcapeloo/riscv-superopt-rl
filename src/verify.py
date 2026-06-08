"""
verify.py — Verificação de corretude de um candidato para ReLU (otimizado uint32).

Níveis:
  - verify_probes:      checagem rápida no conjunto-sonda (loop de RL)
  - verify_strong:      amostra grande estruturada+aleatória (classificação rápida)
  - verify_exhaustive:  varre TODOS os 2^32 inputs (prova/refuta corretude universal)

Também detecta dependência das condições iniciais (a1/a2) — marca do
"reward hacking": um programa que só acerta ReLU porque a1/a2 valiam 0.
"""
from __future__ import annotations
from typing import List, Tuple
import numpy as np
from isa import Action

MASK32 = 0xFFFFFFFF
WORK = (10, 11, 12)  # a0, a1, a2

_rng = np.random.default_rng(0)
PROBES = np.array(sorted(set(
    [0, 1, -1, 2, -2, 7, -7, 255, -255, 1 << 30, -(1 << 30),
     (1 << 31) - 1, -(1 << 31), 0x55555555, -0x55555556, 12345, -12345]
    + [int(v) for v in _rng.integers(-(1 << 31), 1 << 31, size=64)]
)), dtype=np.int64)


def to_u32(x) -> np.ndarray:
    return np.asarray(x, dtype=np.int64).astype(np.uint32)


def relu_expected(a0_u32: np.ndarray) -> np.ndarray:
    """ReLU(x) com x = a0 interpretado com sinal; retorna uint32."""
    return np.maximum(a0_u32.astype(np.int32), np.int32(0)).astype(np.uint32)


def apply_vec(ins: Action, R: dict) -> None:
    op, d, s, im = ins.op, ins.dst, ins.src, ins.imm
    if op == "mv":     R[d] = R[s].copy()
    elif op == "add":  R[d] = (R[d] + R[s]).astype(np.uint32)
    elif op == "sub":  R[d] = (R[d] - R[s]).astype(np.uint32)
    elif op == "and":  R[d] = R[d] & R[s]
    elif op == "or":   R[d] = R[d] | R[s]
    elif op == "xor":  R[d] = R[d] ^ R[s]
    elif op == "srai": R[d] = (R[d].astype(np.int32) >> im).astype(np.uint32)
    elif op == "srli": R[d] = (R[d] >> im).astype(np.uint32)
    elif op == "slli": R[d] = ((R[d] << im) & MASK32).astype(np.uint32)
    elif op == "li":   R[d] = np.full_like(R[d], im & MASK32)
    elif op == "addi": R[d] = (R[d] + np.uint32(im & MASK32)).astype(np.uint32)
    elif op == "andi": R[d] = R[d] & np.uint32(im & MASK32)
    else: raise ValueError(op)


def exec_vec(prog: List[Action], a0_u32: np.ndarray, a1: int = 0, a2: int = 0) -> np.ndarray:
    R = {10: a0_u32.copy(),
         11: np.full_like(a0_u32, a1 & MASK32),
         12: np.full_like(a0_u32, a2 & MASK32)}
    for ins in prog:
        apply_vec(ins, R)
    return R[10]


def verify_probes(prog: List[Action], a1: int = 0, a2: int = 0) -> bool:
    p = to_u32(PROBES)
    return bool(np.array_equal(exec_vec(prog, p, a1, a2), relu_expected(p)))


def _strong_inputs() -> np.ndarray:
    # extremos, vizinhança de 0, potências de dois (+/-), e ~1M aleatórios
    pts = set()
    for k in range(32):
        for base in (1 << k, -(1 << k)):
            for d in (-2, -1, 0, 1, 2):
                pts.add((base + d) & MASK32)
    pts.update(range(0, 4096))
    pts.update((-x) & MASK32 for x in range(0, 4096))
    arr = np.fromiter(pts, dtype=np.uint32)
    rnd = _rng.integers(0, 1 << 32, size=1_000_000, dtype=np.uint64).astype(np.uint32)
    return np.concatenate([arr, rnd])


_STRONG = _strong_inputs()


def verify_strong(prog: List[Action], a1: int = 0, a2: int = 0) -> bool:
    return bool(np.array_equal(exec_vec(prog, _STRONG, a1, a2), relu_expected(_STRONG)))


def _verify_chunk(args) -> Tuple[int, list]:
    prog, lo, n, a1, a2 = args
    a0 = (np.arange(n, dtype=np.uint32) + np.uint32(lo))  # tile [0,2^32) sem int64
    got = exec_vec(prog, a0, a1, a2)
    exp = relu_expected(a0)
    diff = np.nonzero(got != exp)[0]
    ex = []
    if diff.size:
        for idx in diff[:5]:
            xu = int(a0[idx]); ex.append(xu - (1 << 32) if xu >= (1 << 31) else xu)
    return int(diff.size), ex


def verify_exhaustive(prog: List[Action], a1: int = 0, a2: int = 0,
                      chunk_bits: int = 24, workers: int = 12) -> Tuple[bool, int, list]:
    """Varre todos os 2^32 valores de a0 (a1/a2 iniciais dados), em paralelo.
    Retorna (ok, n_mismatch, primeiros_contraexemplos[signed])."""
    import os
    from concurrent.futures import ProcessPoolExecutor
    step = 1 << chunk_bits
    tasks = [(prog, lo, min(step, (1 << 32) - lo), a1, a2)
             for lo in range(0, 1 << 32, step)]
    total_bad, examples = 0, []
    nw = min(workers, os.cpu_count() or 1)
    with ProcessPoolExecutor(max_workers=nw) as ex_pool:
        for bad, ex in ex_pool.map(_verify_chunk, tasks, chunksize=2):
            total_bad += bad
            if len(examples) < 5:
                examples = (examples + ex)[:5]
    return (total_bad == 0, total_bad, examples)


def depends_on_init(prog: List[Action], n_random: int = 32) -> bool:
    p = to_u32(PROBES)
    base = exec_vec(prog, p, 0, 0)
    for _ in range(n_random):
        a1 = int(_rng.integers(0, 1 << 32)); a2 = int(_rng.integers(0, 1 << 32))
        if not np.array_equal(exec_vec(prog, p, a1, a2), base):
            return True
    return False


if __name__ == "__main__":
    import time
    from isa import RELU8
    print("verify_strong(RELU8):", verify_strong(RELU8))
    t = time.time()
    ok, bad, ex = verify_exhaustive(RELU8)
    print(f"exaustivo 2^32: universal={ok} bad={bad} ex={ex} | {time.time()-t:.1f}s")
    print("depende de a1/a2:", depends_on_init(RELU8))
    assert ok
    print("OK: ReLU de 8 bytes PROVADO correto em todos os 2^32 inputs.")
