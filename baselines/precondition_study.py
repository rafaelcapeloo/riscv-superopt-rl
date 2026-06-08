"""
precondition_study.py — Investiga se o ReLU de 6 bytes pode ser tornado CORRETO
sob pré-condições verificáveis (ideia levantada pelo orientando/autor).

Hipóteses testadas, todas com PROVA exaustiva sobre os 2^32 inputs:
  H1. Formulação por complemento (XOR com -1) evita o overflow da negação:
        c.xor a1,a0 ; c.srai a1,31 ; c.and a0,a1   com a1 = -1
      => 6 bytes CORRETO para TODOS os inputs (inclusive INT_MIN)?
  H2. Versão original (negação) com a1=0 é correta no DOMÍNIO sem INT_MIN
      (caso típico de TinyML: ativações int8/int16, |x| < 2^31).
  H3. Mapa completo: para pré-condições a1 ∈ {-1,0,1} (a2=0), quais são os
      menores programas (<=3 instr) PROVADAMENTE corretos? (busca + prova)
  H4. Reuso em laço: existe corpo de 6 bytes que compute ReLU E PRESERVE o
      registrador de pré-condição (para amortizar num laço sobre o tensor)?
"""
from __future__ import annotations
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import numpy as np
from isa import ACTIONS, NAME2ACTION
from verify import (PROBES, apply_vec, relu_expected, to_u32,
                    verify_strong, verify_exhaustive)

MASK = 0xFFFFFFFF
INT_MIN = -(1 << 31)


def fmt(prog):
    code = b"".join(p.encode for p in prog)
    return f"{2*len(prog)}B [{code.hex()}] " + " ; ".join(p.name for p in prog)


def key(R):
    return R[10].tobytes() + R[11].tobytes() + R[12].tobytes()


def bfs_probe_correct(a1c, a2c, max_len=3):
    """Programas (<=max_len) corretos nas sondas, com a1=a1c, a2=a2c iniciais."""
    p = to_u32(PROBES); n = len(p)
    target = relu_expected(p)
    init = {10: p.copy(), 11: np.full(n, a1c & MASK, np.uint32),
            12: np.full(n, a2c & MASK, np.uint32)}
    frontier = {key(init): (init, [])}
    goals = []
    for _ in range(max_len):
        nf = {}
        for R, prog in frontier.values():
            for a in ACTIONS:
                R2 = dict(R); apply_vec(a, R2); pr = prog + [a]
                if np.array_equal(R2[10], target):
                    goals.append(pr)
                k = key(R2)
                if k not in nf:
                    nf[k] = (R2, pr)
        frontier = nf
    # dedup
    seen, out = set(), []
    for g in goals:
        c = b"".join(i.encode for i in g)
        if c not in seen:
            seen.add(c); out.append(g)
    return out


def preserves(prog, regname, init_a1, init_a2):
    """O programa preserva o registrador `regname` (10/11/12)? (nas sondas)"""
    p = to_u32(PROBES)
    R = {10: p.copy(), 11: np.full(len(p), init_a1 & MASK, np.uint32),
         12: np.full(len(p), init_a2 & MASK, np.uint32)}
    before = R[regname].copy()
    for ins in prog:
        apply_vec(ins, R)
    return bool(np.array_equal(R[regname], before))


print("=" * 78)
print("H1. ReLU de 6 bytes por COMPLEMENTO (a1 = -1) — prova exaustiva 2^32")
print("=" * 78)
prog_xor = [NAME2ACTION["c.xor a1,a0"], NAME2ACTION["c.srai a1,31"], NAME2ACTION["c.and a0,a1"]]
print(" ", fmt(prog_xor), " | pré-condição: a1 = -1")
ok, bad, ex = verify_exhaustive(prog_xor, a1=-1)
print(f"  -> universalmente correto (a1=-1)? {ok} | falhas={bad} | contraex={ex}")

print("\n" + "=" * 78)
print("H2. ReLU de 6 bytes original (negação, a1 = 0) — onde falha?")
print("=" * 78)
prog_sub = [NAME2ACTION["c.sub a1,a0"], NAME2ACTION["c.srai a1,31"], NAME2ACTION["c.and a0,a1"]]
print(" ", fmt(prog_sub), " | pré-condição: a1 = 0")
ok2, bad2, ex2 = verify_exhaustive(prog_sub, a1=0)
print(f"  -> universalmente correto? {ok2} | falhas={bad2} | contraex={ex2}")
print(f"  -> correto no DOMÍNIO que exclui INT_MIN? {bad2 == 1 and ex2 == [INT_MIN]}")

print("\n" + "=" * 78)
print("H3. Mapa de pré-condições: menor ReLU provado correto por a1 ∈ {-1,0,1}")
print("=" * 78)
for a1c in (-1, 0, 1):
    goals = bfs_probe_correct(a1c, 0, max_len=3)
    proven = []
    for g in goals:
        if verify_strong(g, a1=a1c):
            okk, badk, _ = verify_exhaustive(g, a1=a1c)
            if okk:
                proven.append(g)
    if proven:
        proven.sort(key=len)
        m = len(proven[0])
        smalls = [g for g in proven if len(g) == m]
        print(f"  a1={a1c:>2}: menor PROVADO correto = {2*m} bytes | {len(smalls)} solução(ões); ex.:")
        for g in smalls[:4]:
            print("        ", fmt(g))
    else:
        print(f"  a1={a1c:>2}: nenhum programa <=6 bytes provado universalmente correto")

print("\n" + "=" * 78)
print("H4. Reuso em laço: o corpo de 6 bytes preserva o registrador de pré-condição?")
print("=" * 78)
print(f"  XOR-6B (a1=-1): preserva a1? {preserves(prog_xor, 11, -1, 0)}  "
      f"(se NÃO, precisa recarregar -1 a cada iteração)")
print(f"  SUB-6B (a1=0):  preserva a1? {preserves(prog_sub, 11, 0, 0)}")
print("\n  -> Se não preserva, o laço sobre o tensor precisa de 'c.li a1,const' (2B)")
print("     por elemento => custo amortizado volta a 8 bytes. O ganho de 6 bytes")
print("     vale quando a pré-condição é garantida pelo contexto (registrador")
print("     dedicado a -1, ou domínio de entrada comprovadamente sem INT_MIN).")
