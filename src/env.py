"""
env.py — Ambiente Gymnasium para superotimização de microkernels RISC-V via RL.

Formulação como MDP:
  - Estado:    valores dos registradores (a0,a1,a2) sobre um conjunto-sonda de
               entradas -> é um estado de Markov (determina a saída futura nas
               sondas). Inclui também o passo atual (orçamento de tamanho).
  - Ação:      escolher a próxima instrução do conjunto curado RV32IMC/RVC,
               ou STOP (encerrar o programa).
  - Recompensa: penalidade pequena por instrução (incentiva código curto);
               ao encerrar, recompensa por corretude nas sondas + bônus por
               compactação (menos bytes).

Parâmetro `random_init`:
  - False -> a1=a2=0 fixos ("condições iniciais simples"): o agente pode achar
            soluções menores porém dependentes de init (reward hacking).
  - True  -> a1/a2 aleatórios a cada episódio: força soluções robustas
            (candidatas a universalmente corretas).
"""
from __future__ import annotations
from typing import Optional
import numpy as np
import gymnasium as gym
from gymnasium import spaces

from isa import CURATED
from verify import apply_vec, relu_expected, MASK32

# Espaço de ações do agente: subconjunto curado (ver isa.CURATED).
ENV_ACTIONS = CURATED

# Sondas do ambiente (pequenas, representativas). A verificação final é exaustiva.
ENV_PROBES = np.array(
    [0, 1, -1, 2, -2, 5, -5, 100, -100, 1000, -1000,
     1 << 30, -(1 << 30), (1 << 31) - 1, -(1 << 31), 42],
    dtype=np.int64,
).astype(np.uint32)

N_ACTIONS = len(ENV_ACTIONS)
STOP = N_ACTIONS


def _signed_norm(u32: np.ndarray) -> np.ndarray:
    """uint32 -> float em [-1,1) pela interpretação com sinal."""
    return (u32.astype(np.int32).astype(np.float32)) / np.float32(1 << 31)


class SuperoptReLUEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, max_len: int = 8, random_init: bool = False,
                 step_cost: float = 0.05, correct_reward: float = 20.0,
                 size_weight: float = 1.0, shaping: float = 3.0,
                 fixed_a1: int = 0, fixed_a2: int = 0,
                 seed: Optional[int] = None):
        super().__init__()
        self.max_len = max_len
        self.random_init = random_init
        self.step_cost = step_cost
        self.correct_reward = correct_reward
        self.size_weight = size_weight
        self.shaping = shaping
        self.fixed_a1 = fixed_a1   # pré-condição (ex.: -1 destrava 6 bytes)
        self.fixed_a2 = fixed_a2
        self.np_random_, _ = gym.utils.seeding.np_random(seed)

        self.n_probes = len(ENV_PROBES)
        self.target = relu_expected(ENV_PROBES)
        self.action_space = spaces.Discrete(N_ACTIONS + 1)
        # obs: 3 regs * n_probes (normalizado) + passo normalizado
        self.observation_space = spaces.Box(
            low=-1.0, high=1.0, shape=(3 * self.n_probes + 1,), dtype=np.float32)
        self._reset_state()

    def _reset_state(self, a1: int = 0, a2: int = 0):
        self.R = {10: ENV_PROBES.copy(),
                  11: np.full(self.n_probes, a1 & MASK32, dtype=np.uint32),
                  12: np.full(self.n_probes, a2 & MASK32, dtype=np.uint32)}
        self.prog = []

    def _obs(self) -> np.ndarray:
        step_feat = np.float32(len(self.prog) / max(1, self.max_len))
        return np.concatenate([
            _signed_norm(self.R[10]), _signed_norm(self.R[11]),
            _signed_norm(self.R[12]), np.array([step_feat], dtype=np.float32)])

    def _frac_correct(self) -> float:
        return float(np.mean(self.R[10] == self.target))

    def reset(self, *, seed: Optional[int] = None, options=None):
        if seed is not None:
            self.np_random_, _ = gym.utils.seeding.np_random(seed)
        if self.random_init:
            a1 = int(self.np_random_.integers(0, 1 << 32))
            a2 = int(self.np_random_.integers(0, 1 << 32))
        else:
            a1, a2 = self.fixed_a1, self.fixed_a2
        self._reset_state(a1, a2)
        return self._obs(), {}

    def step(self, action: int):
        terminated = False
        reward = 0.0
        if action == STOP or len(self.prog) >= self.max_len:
            terminated = True
        else:
            f_before = self._frac_correct()
            ins = ENV_ACTIONS[action]
            apply_vec(ins, self.R)
            self.prog.append(ins)
            reward -= self.step_cost
            # shaping baseado em potencial: recompensa o PROGRESSO em direção ao
            # alvo a cada passo (sinal denso) -> ajuda a escapar de ótimos locais.
            reward += self.shaping * (self._frac_correct() - f_before)
            if len(self.prog) >= self.max_len:
                terminated = True

        if terminated:
            frac = self._frac_correct()
            if frac >= 1.0:
                used_bytes = 2 * len(self.prog)
                # recompensa grande por corretude, MENOS o tamanho -> pressiona
                # fortemente em direção ao menor programa correto.
                reward += self.correct_reward - self.size_weight * used_bytes
        info = {"prog": list(self.prog), "frac": self._frac_correct(),
                "bytes": 2 * len(self.prog)}
        return self._obs(), float(reward), terminated, False, info


if __name__ == "__main__":
    from isa import RELU8, NAME2ACTION
    env = SuperoptReLUEnv()
    obs, _ = env.reset()
    print("obs shape:", obs.shape, "| n_actions:", env.action_space.n)
    # Reproduz RELU8 escolhendo as ações certas
    idx = {a.name: i for i, a in enumerate(ENV_ACTIONS)}
    tot = 0.0
    for p in RELU8:
        obs, r, term, trunc, info = env.step(idx[p.name])
        tot += r
    obs, r, term, trunc, info = env.step(STOP)
    tot += r
    print(f"RELU8 -> frac={info['frac']} bytes={info['bytes']} recompensa_total={tot:.2f} term={term}")
