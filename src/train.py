"""
train.py — Treina um agente PPO (Stable-Baselines3) para descobrir microkernels
RISC-V compactos no ambiente SuperoptReLUEnv.

Rastreia o MELHOR programa descoberto durante o treino (correto nas sondas e
com menos bytes) — essa é a "descoberta" do agente — e o verifica
exaustivamente (2^32). Salva curva de aprendizado, modelo e resultados.

Uso:
  python src/train.py --timesteps 300000 --n-envs 8 --seed 0
  python src/train.py --random-init     # força soluções robustas (universais)
"""
from __future__ import annotations
import argparse, json, os, sys
sys.path.insert(0, os.path.dirname(__file__))

import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import SubprocVecEnv, DummyVecEnv
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.utils import set_random_seed
from stable_baselines3.common.logger import configure

from env import SuperoptReLUEnv
from verify import verify_strong, verify_exhaustive, depends_on_init

RESULTS = os.path.join(os.path.dirname(__file__), "..", "results")
MODELS = os.path.join(os.path.dirname(__file__), "..", "models")


def make_env(rank, random_init, max_len, seed, fixed_a1=0):
    def _init():
        env = SuperoptReLUEnv(max_len=max_len, random_init=random_init,
                              fixed_a1=fixed_a1, seed=seed + rank)
        return Monitor(env)
    return _init


class BestProgramCallback(BaseCallback):
    """Guarda o menor programa 100% correto (nas sondas) visto em qualquer
    episódio durante o treino, e a curva de descobertas."""
    def __init__(self):
        super().__init__()
        self.best_prog = None
        self.best_bytes = 1 << 30
        self.history = []  # (timesteps, best_bytes)

    def _on_step(self) -> bool:
        for info in self.locals.get("infos", []):
            if info.get("frac", 0.0) >= 1.0:
                b = info.get("bytes", 1 << 30)
                if 0 < b < self.best_bytes:
                    self.best_bytes = b
                    self.best_prog = info.get("prog")
                    self.history.append((int(self.num_timesteps), int(b)))
                    names = " ; ".join(p.name for p in self.best_prog)
                    print(f"  [descoberta] t={self.num_timesteps} bytes={b}: {names}")
        return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--timesteps", type=int, default=300_000)
    ap.add_argument("--n-envs", type=int, default=8)
    ap.add_argument("--max-len", type=int, default=8)
    ap.add_argument("--random-init", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tag", type=str, default="fixedinit")
    ap.add_argument("--ent-coef", type=float, default=0.04)
    ap.add_argument("--a1-init", type=int, default=0,
                    help="valor inicial de a1 (pré-condição; -1 destrava 6 bytes)")
    args = ap.parse_args()
    set_random_seed(args.seed)
    os.makedirs(RESULTS, exist_ok=True); os.makedirs(MODELS, exist_ok=True)

    VecCls = SubprocVecEnv if args.n_envs > 1 else DummyVecEnv
    venv = VecCls([make_env(i, args.random_init, args.max_len, args.seed, args.a1_init)
                   for i in range(args.n_envs)])

    logdir = os.path.join(RESULTS, f"sb3_{args.tag}")
    model = PPO("MlpPolicy", venv, seed=args.seed, verbose=0,
                n_steps=512, batch_size=512, gae_lambda=0.95, gamma=0.99,
                ent_coef=args.ent_coef, learning_rate=3e-4,
                policy_kwargs=dict(net_arch=[128, 128]))
    model.set_logger(configure(logdir, ["stdout", "csv"]))

    cb = BestProgramCallback()
    print(f"Treinando PPO: timesteps={args.timesteps} n_envs={args.n_envs} "
          f"random_init={args.random_init} tag={args.tag}")
    model.learn(total_timesteps=args.timesteps, callback=cb, progress_bar=False)

    venv.close()
    model.save(os.path.join(MODELS, f"ppo_{args.tag}"))

    out = {"tag": args.tag, "random_init": args.random_init, "seed": args.seed,
           "timesteps": args.timesteps, "best_bytes": cb.best_bytes,
           "history": cb.history}
    if cb.best_prog:
        code = b"".join(p.encode for p in cb.best_prog)
        names = [p.name for p in cb.best_prog]
        # verifica sob a MESMA pré-condição usada no treino (a1 = a1_init)
        ok, bad, ex = verify_exhaustive(cb.best_prog, a1=args.a1_init)
        out.update({
            "best_prog": names, "best_hex": code.hex(), "a1_init": args.a1_init,
            "probe_correct": verify_strong(cb.best_prog, a1=args.a1_init),
            "exhaustive_correct": ok, "exhaustive_bad": bad,
            "counterexamples": ex, "depends_on_init": depends_on_init(cb.best_prog),
        })
        print("\n=== MELHOR PROGRAMA DESCOBERTO PELO PPO ===")
        print(f"  bytes={cb.best_bytes} hex={code.hex()}")
        print("  " + " ; ".join(names))
        print(f"  universal(2^32)={ok} | falha_em={bad} | depende_init={out['depends_on_init']}")
        if not ok:
            print(f"  >>> REWARD HACKING: correto nas sondas mas falha em {bad} "
                  f"inputs (ex.: {ex})")
    else:
        print("Nenhum programa 100% correto encontrado.")

    with open(os.path.join(RESULTS, f"ppo_{args.tag}.json"), "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nResultados salvos em results/ppo_{args.tag}.json")


if __name__ == "__main__":
    main()
