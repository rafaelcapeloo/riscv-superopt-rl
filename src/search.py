"""
search.py — Oráculo de busca exaustiva (superotimizador) para ReLU.

BFS por comprimento sobre o espaço de ações, deduplicando por "estado nas
sondas" (valores de a0/a1/a2 num conjunto-sonda PEQUENO -> baixo uso de
memória). Encontra o MENOR programa que computa ReLU nas sondas. Triagem
rápida com verify_strong; PROVA exaustiva (2^32) só nos finalistas. Separa:

  - menor programa "sonda-correto"   (pode ser truque dependente de init)
  - menor programa PROVADO universal (correto para todos os 2^32 inputs)

Verdade-fundamental contra a qual comparamos o agente PPO.

NB: usa um conjunto-sonda enxuto só para a busca; toda solução candidata é
depois reavaliada com verify_strong (amostra grande) e verify_exhaustive (2^32),
de modo que falsos positivos da sonda pequena são filtrados.
"""
from __future__ import annotations
from typing import List, Tuple, Dict
import numpy as np
from isa import ACTIONS, Action
from verify import (apply_vec, relu_expected, to_u32,
                    verify_strong, verify_exhaustive, depends_on_init)

MASK32 = 0xFFFFFFFF

# Sonda enxuta (28 valores) só para a BFS — estados pequenos = pouca memória.
SEARCH_PROBES = to_u32(np.array(sorted(set([
    0, 1, -1, 2, -2, 3, -3, 5, -5, 7, -7, 15, -16, 255, -256,
    1000, -1000, 12345, -12345, 1 << 30, -(1 << 30),
    (1 << 31) - 1, -(1 << 31), 0x55555555, -0x55555556, 0x0F0F0F0F, -0x0F0F0F10, 65536,
])), dtype=np.int64))
TARGET = relu_expected(SEARCH_PROBES)


def _initial_state() -> Dict[int, np.ndarray]:
    z = np.zeros(len(SEARCH_PROBES), dtype=np.uint32)
    return {10: SEARCH_PROBES.copy(), 11: z.copy(), 12: z.copy()}


def _key(R: Dict[int, np.ndarray]) -> bytes:
    return R[10].tobytes() + R[11].tobytes() + R[12].tobytes()


def bfs(max_len: int = 5, frontier_cap: int = 1_200_000) -> Dict[int, List[List[Action]]]:
    init = _initial_state()
    frontier: Dict[bytes, Tuple[Dict[int, np.ndarray], List[Action]]] = {_key(init): (init, [])}
    goals_by_len: Dict[int, List[List[Action]]] = {}
    for length in range(1, max_len + 1):
        new_frontier: Dict[bytes, Tuple[Dict[int, np.ndarray], List[Action]]] = {}
        goals: List[List[Action]] = []
        for _, (R, prog) in frontier.items():
            for a in ACTIONS:
                R2 = dict(R)
                apply_vec(a, R2)
                prog2 = prog + [a]
                if np.array_equal(R2[10], TARGET):
                    goals.append(prog2)
                k = _key(R2)
                if k not in new_frontier:
                    new_frontier[k] = (R2, prog2)
        if goals:
            goals_by_len[length] = goals
        print(f"  nivel {length}: estados distintos={len(new_frontier):>8} | "
              f"sonda-corretos={len(goals)}", flush=True)
        frontier = new_frontier
        if len(frontier) > frontier_cap:
            print(f"  (frontier > {frontier_cap}; parando expansao em prol da memoria)", flush=True)
            break
    return goals_by_len


def fmt(prog: List[Action]) -> str:
    code = b"".join(p.encode for p in prog)
    return f"{2*len(prog)}B [{code.hex()}]  " + " ; ".join(p.name for p in prog)


def _dedup(progs: List[List[Action]]) -> List[List[Action]]:
    seen, out = set(), []
    for p in progs:
        c = b"".join(i.encode for i in p)
        if c not in seen:
            seen.add(c); out.append(p)
    return out


def main():
    print("=" * 72, flush=True)
    print("BUSCA EXAUSTIVA (superotimizador) — ReLU(x)=max(x,0), a0->a0", flush=True)
    print(f"Acoes: {len(ACTIONS)} | sondas-busca: {len(SEARCH_PROBES)}", flush=True)
    print("=" * 72, flush=True)
    goals_by_len = bfs()
    if not goals_by_len:
        print("Nenhuma solucao sonda-correta ate o limite."); return

    min_probe_len = min(goals_by_len)
    mins = _dedup(goals_by_len[min_probe_len])
    print(f"\n>>> Menor SONDA-correto: {min_probe_len} instr ({2*min_probe_len} bytes), "
          f"{len(mins)} distintos. Exemplos:", flush=True)
    for prog in mins[:8]:
        print("   ", fmt(prog), flush=True)

    # Triagem rapida por nivel (verify_strong) -> 1o nivel universal
    print("\nTriagem (verify_strong) por nivel:", flush=True)
    first_universal = None
    cheats_min = []
    for length in sorted(goals_by_len):
        progs = _dedup(goals_by_len[length])
        uni = [p for p in progs if verify_strong(p)]
        cheat = [p for p in progs if p not in uni]
        print(f"  nivel {length} ({2*length}B): universal~={len(uni)} | truques={len(cheat)}", flush=True)
        if length == min_probe_len:
            cheats_min = cheat
        if uni and first_universal is None:
            first_universal = (length, uni)
            break

    if cheats_min:
        print(f"\n>>> No menor nivel ha {len(cheats_min)} solucao(oes) SONDA-corretas "
              f"NAO universais (reward hacking). PROVA de falha:", flush=True)
        for prog in cheats_min[:3]:
            ok, bad, ex = verify_exhaustive(prog, workers=6)
            print("   ", fmt(prog), flush=True)
            print(f"      universal={ok} | falha_em={bad} inputs | contraex(signed)={ex}"
                  f" | depende_a1a2_init={depends_on_init(prog)}", flush=True)

    if first_universal:
        L, progs = first_universal
        print(f"\n>>> Menor candidato UNIVERSAL: {L} instr ({2*L} bytes). Provando (2^32)...", flush=True)
        proven = []
        for prog in progs[:8]:
            ok, bad, ex = verify_exhaustive(prog, workers=6)
            print("   ", "PROVADO" if ok else f"REPROVADO(bad={bad})", fmt(prog), flush=True)
            if ok:
                proven.append(prog)
        print("\n" + "=" * 72, flush=True)
        print("RESULTADO FINAL", flush=True)
        print(f"  menor SONDA-correto:     {2*min_probe_len} bytes", flush=True)
        print(f"  menor PROVADO universal: {2*L} bytes", flush=True)
        if proven:
            print(f"  exemplo universal: {fmt(proven[0])}", flush=True)
        print("=" * 72, flush=True)
        # salva resultado
        import json, os
        res = {"min_probe_bytes": 2 * min_probe_len,
               "min_universal_bytes": 2 * L,
               "min_probe_examples": [[i.name for i in p] for p in mins[:8]],
               "min_universal_example": [i.name for i in proven[0]] if proven else None,
               "min_universal_hex": b"".join(i.encode for i in proven[0]).hex() if proven else None,
               "cheats_min": [[i.name for i in p] for p in cheats_min[:5]]}
        os.makedirs(os.path.join(os.path.dirname(__file__), "..", "results"), exist_ok=True)
        with open(os.path.join(os.path.dirname(__file__), "..", "results", "search_oracle.json"), "w") as f:
            json.dump(res, f, indent=2)
        print("Salvo em results/search_oracle.json", flush=True)


if __name__ == "__main__":
    main()
