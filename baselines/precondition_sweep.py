"""
precondition_sweep.py — Caracterização COMPLETA da pré-condição de registrador
que habilita o ReLU de 6 bytes (extensão do precondition_study.py).

Pergunta central: para QUAIS valores iniciais de a1 existe um programa de
3 instruções (6 bytes) universalmente correto? Em particular:
  (a) a1 = 0 habilita algo?           [resposta esperada: NÃO — já provado]
  (b) a1 = -1 é o único valor?        [resposta esperada: NÃO]

Argumento analítico (verificado aqui por prova exaustiva em vários pontos):
no kernel  c.xor a1,a0 ; c.srai a1,31 ; c.and a0,a1  a máscara produzida é
   m = sra31(a1 XOR x) = broadcast( sign(a1) XOR sign(x) ),
ou seja, depende de a1 SOMENTE através do bit de sinal. Logo, se o kernel é
correto para a1 = -1 (provado sobre os 2^32 inputs), ele é correto para TODO
a1 < 0. Reciprocamente, para a1 >= 0 a máscara sai invertida (retorna a parte
negativa, não o ReLU), então NENHUM a1 >= 0 funciona para esse kernel.

Etapas:
  S1. Prova exaustiva (2^32) do kernel XOR para varios a1 < 0 alem de -1
      (incluindo INT_MIN e valores arbitrarios), e refutacao rapida p/ a1>=0.
  S2. Varredura de EXISTÊNCIA: para uma grade de valores de a1 (negativos,
      zero, positivos), enumeram-se TODOS os programas de ate 3 instrucoes do
      conjunto de 57 e listam-se os sonda-corretos; cada sobrevivente de uma
      triagem forte e PROVADO exaustivamente. Resultado: o conjunto de a1 que
      admite ReLU de 6 bytes e exatamente o dos negativos (na grade).
  S3. O kernel SUB (c.sub a1,a0;...) exige exatamente a1 = -1? (-1-x = ~x)
  S4. Preservacao da pre-condicao generalizada: apos o kernel XOR, a1 = m,
      que e -1 quando x >= 0 (pre-condicao MANTIDA) e 0 quando x < 0
      (pre-condicao perdida) — relevante para amortizacao em laco.

Saida: results/precondition_sweep.json
"""
from __future__ import annotations
import json, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import numpy as np
from isa import ACTIONS, NAME2ACTION
from verify import (PROBES, apply_vec, relu_expected, to_u32,
                    verify_strong, verify_exhaustive)

MASK = 0xFFFFFFFF
INT_MIN = -(1 << 31)
INT_MAX = (1 << 31) - 1
RES = os.path.join(os.path.dirname(__file__), "..", "results")

XOR6 = [NAME2ACTION["c.xor a1,a0"], NAME2ACTION["c.srai a1,31"], NAME2ACTION["c.and a0,a1"]]
SUB6 = [NAME2ACTION["c.sub a1,a0"], NAME2ACTION["c.srai a1,31"], NAME2ACTION["c.and a0,a1"]]


def fmt(prog):
    code = b"".join(p.encode for p in prog)
    return f"{2*len(prog)}B [{code.hex()}] " + " ; ".join(p.name for p in prog)


def key(R):
    return R[10].tobytes() + R[11].tobytes() + R[12].tobytes()


def probe_correct_upto3(a1c, a2c=0):
    """Enumera (BFS dedup) os programas de ate 3 instrucoes sonda-corretos."""
    p = to_u32(PROBES); n = len(p)
    target = relu_expected(p)
    init = {10: p.copy(), 11: np.full(n, a1c & MASK, np.uint32),
            12: np.full(n, a2c & MASK, np.uint32)}
    frontier = {key(init): (init, [])}
    goals = []
    for _ in range(3):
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
    seen, out = set(), []
    for g in goals:
        c = b"".join(i.encode for i in g)
        if c not in seen:
            seen.add(c); out.append(g)
    return out


def main():
    out = {}

    print("=" * 78)
    print("S1. Kernel XOR-6B: generalizacao da pre-condicao a1 = -1  ->  a1 < 0")
    print("=" * 78)
    print(" ", fmt(XOR6))
    s1 = {}
    for a1c in (-1, -2, -123456789, INT_MIN):
        ok, bad, ex = verify_exhaustive(XOR6, a1=a1c)
        print(f"  a1={a1c:>12}: universalmente correto? {ok} | falhas={bad}")
        s1[str(a1c)] = {"universal": bool(ok), "bad": int(bad)}
    # refutacao rapida (sondas bastam) para a1 >= 0
    for a1c in (0, 1, 2, INT_MAX):
        okp = verify_strong(XOR6, a1=a1c)
        print(f"  a1={a1c:>12}: correto em amostra grande? {okp}  (esperado: False)")
        s1[str(a1c)] = {"universal": False, "strong_sample": bool(okp)}
    out["S1_xor_kernel_by_a1"] = s1

    print()
    print("=" * 78)
    print("S2. Varredura de existencia: ha ALGUM programa de 6B correto, por a1?")
    print("=" * 78)
    grid = [0, 1, -1, 2, -2, 3, -3, 16, -16, 255, -255, 256, -256,
            4096, -4096, 65536, -65536, 1 << 20, -(1 << 20),
            123456789, -123456789, 1 << 30, -(1 << 30), INT_MAX, INT_MIN,
            -42, 42, -7, 7]
    s2 = {}
    for a1c in grid:
        cands = probe_correct_upto3(a1c)
        strong = [g for g in cands if verify_strong(g, a1=a1c)]
        proven = []
        for g in strong[:4]:
            ok, bad, _ = verify_exhaustive(g, a1=a1c)
            if ok:
                proven.append(g)
        tag = "SIM" if proven else "nao"
        print(f"  a1={a1c:>12}: sonda-corretos={len(cands):>2} | "
              f"triagem-forte={len(strong)} | PROVADOS={len(proven)} -> 6B? {tag}")
        for g in proven:
            print("       ", fmt(g))
        s2[str(a1c)] = {"probe_correct": len(cands),
                        "strong": len(strong),
                        "proven": [[i.name for i in g] for g in proven]}
    out["S2_existence_sweep"] = s2
    neg_ok = all(bool(s2[str(v)]["proven"]) for v in grid if v < 0)
    nonneg_none = all(not s2[str(v)]["proven"] for v in grid if v >= 0)
    print(f"\n  -> TODO a1<0 da grade admite 6B provado?   {neg_ok}")
    print(f"  -> NENHUM a1>=0 da grade admite 6B provado? {nonneg_none}")
    out["S2_summary"] = {"all_negative_admit_6B": bool(neg_ok),
                         "no_nonnegative_admits_6B": bool(nonneg_none)}

    print()
    print("=" * 78)
    print("S3. Kernel SUB-6B exige exatamente a1 = -1 (pois -1 - x = ~x)")
    print("=" * 78)
    print(" ", fmt(SUB6))
    s3 = {}
    ok, bad, _ = verify_exhaustive(SUB6, a1=-1)
    print(f"  a1=-1: universalmente correto? {ok} | falhas={bad}")
    s3["-1"] = {"universal": bool(ok), "bad": int(bad)}
    for a1c in (-2, -3, 0, 1, INT_MIN):
        okp = verify_strong(SUB6, a1=a1c)
        print(f"  a1={a1c:>12}: correto em amostra grande? {okp}")
        s3[str(a1c)] = {"strong_sample": bool(okp)}
    out["S3_sub_kernel"] = s3

    print()
    print("=" * 78)
    print("S4. Preservacao da pre-condicao generalizada (a1 < 0) pelo kernel XOR")
    print("=" * 78)
    p = to_u32(PROBES)
    R = {10: p.copy(), 11: np.full(len(p), (-1) & MASK, np.uint32),
         12: np.zeros(len(p), np.uint32)}
    for ins in XOR6:
        apply_vec(ins, R)
    a1_after = R[11].view(np.int32)
    x_signed = p.view(np.int32)
    kept = a1_after < 0
    print("  apos o kernel, a1 = mascara m:")
    print(f"    x >= 0  ->  a1 = -1 (pre-condicao a1<0 MANTIDA):  "
          f"{bool(np.all(kept[x_signed >= 0]))}")
    print(f"    x <  0  ->  a1 =  0 (pre-condicao PERDIDA):       "
          f"{bool(np.all(~kept[x_signed < 0]))}")
    out["S4_precondition_preservation"] = {
        "kept_when_x_nonneg": bool(np.all(kept[x_signed >= 0])),
        "lost_when_x_neg": bool(np.all(~kept[x_signed < 0]))}

    os.makedirs(RES, exist_ok=True)
    with open(os.path.join(RES, "precondition_sweep.json"), "w") as f:
        json.dump(out, f, indent=2)
    print("\nSalvo em results/precondition_sweep.json")


if __name__ == "__main__":
    main()
