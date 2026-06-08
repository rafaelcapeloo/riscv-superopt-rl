"""
demo_reward_hacking.py — Demonstra como uma busca/recompensa SEM verificação
exaustiva "descobre" microkernels ReLU menores que o ótimo real (8 bytes) que,
no entanto, estão ERRADOS para a maioria das entradas.

Isso explica, de forma rigorosa, a origem provável da alegação original de
"6 bytes sob condições iniciais simples": é um artefato de *reward hacking*
(corretude apenas no conjunto de teste fraco / em condições iniciais
favoráveis), refutado pela verificação sobre os 2^32 inputs.

Para cada cenário: acha o MENOR programa correto nas sondas fracas e mostra
se ele sobrevive à verificação exaustiva.
"""
from __future__ import annotations
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import numpy as np
from isa import ACTIONS
from verify import apply_vec, relu_expected, to_u32, verify_exhaustive, depends_on_init

MAX_LEN = 4


def _key(R):
    return R[10].tobytes() + R[11].tobytes() + R[12].tobytes()


def bfs_shortest(probes, a1_arr, a2_arr, max_len=MAX_LEN):
    target = relu_expected(probes)
    init = {10: probes.copy(), 11: a1_arr.copy(), 12: a2_arr.copy()}
    if np.array_equal(init[10], target):
        return []  # programa vazio já "acerta" (ex.: sondas só não-negativas)
    frontier = {_key(init): (init, [])}
    for _ in range(1, max_len + 1):
        new = {}
        for R, prog in frontier.values():
            for a in ACTIONS:
                R2 = dict(R); apply_vec(a, R2); prog2 = prog + [a]
                if np.array_equal(R2[10], target):
                    return prog2
                k = _key(R2)
                if k not in new:
                    new[k] = (R2, prog2)
        frontier = new
    return None


def fmt(prog):
    if prog == []:
        return "0B [] (programa vazio: nao faz nada)"
    code = b"".join(p.encode for p in prog)
    return f"{2*len(prog)}B [{code.hex()}]  " + " ; ".join(p.name for p in prog)


def main():
    n = lambda lst: to_u32(np.array(lst, dtype=np.int64))
    z = lambda p: np.zeros(len(p), dtype=np.uint32)

    weak_sets = {
        "so nao-negativos {0,1,2,5,100}": n([0, 1, 2, 5, 100]),
        "minimo {-1,0,1}":                n([-1, 0, 1]),
        "pequeno {-2,-1,0,1,2}":          n([-2, -1, 0, 1, 2]),
        "simples {-5,-1,0,3,7}":          n([-5, -1, 0, 3, 7]),
    }
    print("=" * 92)
    print("DEMONSTRACAO DE REWARD HACKING — busca sem verificacao exaustiva")
    print("(otimo REAL e provado = 8 bytes; qualquer coisa menor 'correta' nas sondas e' suspeita)")
    print("=" * 92)
    print(f"{'cenario':40} {'init':14} {'menor':>6} {'universal?':>11} {'falha_em':>10}")
    print("-" * 92)

    rows = []
    for label, probes in weak_sets.items():
        for init_label, a1, a2 in [("a1=a2=0", z(probes), z(probes)),
                                   ("a1=x(dup)", probes.copy(), z(probes))]:
            prog = bfs_shortest(probes, a1, a2)
            if prog is None:
                print(f"{label:40} {init_label:14} {'>'+str(2*MAX_LEN)+'B':>6}")
                continue
            nbytes = 2 * len(prog)
            if prog == []:
                ok, bad = True, 0  # vazio = identidade (correto so' se todas sondas >=0)
                ex = []
            else:
                ok, bad, ex = verify_exhaustive(prog, workers=6)
            tag = "SIM" if ok else "NAO"
            print(f"{label:40} {init_label:14} {nbytes:>5}B {tag:>11} {bad:>10}")
            rows.append((label, init_label, fmt(prog), ok, bad, ex))

    print("\nDetalhe dos artefatos < 8 bytes que FALHAM a verificacao exaustiva:")
    for label, init_label, f, ok, bad, ex in rows:
        b = int(f.split("B")[0]) if f[0].isdigit() else 99
        if not ok and b < 8:
            print(f"  [{label} | {init_label}] {f}")
            print(f"     -> ERRADO em {bad} de 2^32 inputs (ex. signed: {ex})")
    print("\nConclusao: codigos < 8 bytes so' 'funcionam' nas sondas fracas/condicoes")
    print("favoraveis; a verificacao exaustiva os refuta. O menor ReLU CORRETO e' 8 bytes.")


if __name__ == "__main__":
    main()
