"""
figures.py — Gera as figuras do TCC (PDF vetorial) a partir dos resultados.
Salva em ../../TCC/figuras/ para inclusão direta no LaTeX.
"""
from __future__ import annotations
import glob, json, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

HERE = os.path.dirname(__file__)
RES = os.path.join(HERE, "..", "results")
OUT = os.path.abspath(os.path.join(HERE, "..", "..", "TCC", "figuras"))
os.makedirs(OUT, exist_ok=True)

plt.rcParams.update({
    "font.size": 11, "font.family": "serif", "axes.grid": True,
    "grid.alpha": 0.3, "axes.axisbelow": True, "figure.dpi": 150,
})
C_OPT = "#1f77b4"; C_GOOD = "#2ca02c"; C_BAD = "#d62728"; C_GREY = "#7f7f7f"


def save(fig, name):
    p = os.path.join(OUT, name)
    fig.savefig(p, bbox_inches="tight"); plt.close(fig)
    print("salvo:", p)


# ----------------------------------------------------------------- Fig 1: bytes
def fig_bytes():
    labels = ["GCC\n-O0", "clang\n-O0", "GCC\n-Os", "clang\n-Os",
              "Superopt\n(uncond.)", "Superopt\n(precond.)"]
    vals = [30, 52, 8, 10, 8, 6]
    colors = [C_GREY, C_GREY, C_GOOD, C_GOOD, C_OPT, C_OPT]
    fig, ax = plt.subplots(figsize=(7.4, 4.0))
    bars = ax.bar(labels, vals, color=colors, edgecolor="black", linewidth=0.6)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width()/2, v + 0.8, str(v), ha="center", fontsize=10)
    ax.axhline(8, color=C_OPT, ls="--", lw=1, alpha=0.7)
    ax.text(3.5, 13.5, "proven optimum: 8 B", color=C_OPT, fontsize=8.5,
            ha="center", va="bottom")
    ax.set_ylabel("code size of ReLU (bytes, body w/o return)")
    ax.set_ylim(0, 58)
    ax.tick_params(axis="x", labelsize=9)
    save(fig, "fig_bytes_comparison.pdf")


# -------------------------------------------------- Fig 2: precondition frontier
def fig_frontier():
    fig, ax = plt.subplots(figsize=(7.0, 3.4))
    scen = ["No assumption\n(general function)",
            "Domain excludes INT_MIN\n(int8/int16 activations)",
            "Scratch register < 0\n(complement form)"]
    sizes = [8, 6, 6]
    cols = [C_OPT, C_GOOD, C_GOOD]
    bars = ax.barh(scen, sizes, color=cols, edgecolor="black", linewidth=0.6)
    for b, v in zip(bars, sizes):
        ax.text(v + 0.1, b.get_y() + b.get_height()/2, f"{v} B", va="center", fontsize=10)
    ax.set_xlim(0, 9)
    ax.invert_yaxis()
    ax.set_xlabel("minimum proven-correct code size (bytes)")
    save(fig, "fig_frontier.pdf")


# ------------------------------------------------------ Fig 3: learning curves
def _read_progress(tag_glob):
    curves = []
    for d in sorted(glob.glob(os.path.join(RES, tag_glob))):
        csvp = os.path.join(d, "progress.csv")
        if not os.path.exists(csvp):
            continue
        try:
            import pandas as pd
            df = pd.read_csv(csvp)
            xcol = "time/total_timesteps"
            ycol = "rollout/ep_rew_mean"
            if xcol in df and ycol in df:
                curves.append((df[xcol].values, df[ycol].values))
        except Exception as e:
            print("skip", d, e)
    return curves


def fig_learning():
    fig, ax = plt.subplots(figsize=(7.0, 3.8))
    for glb, color, lab in [("sb3_uncond_s*", C_OPT, "no precondition (optimum 8 B)"),
                            ("sb3_prec_s*", C_GOOD, "precondition a1=-1 (optimum 6 B)")]:
        curves = _read_progress(glb)
        if not curves:
            continue
        # interpola em grade comum p/ média±desvio
        xmax = min(c[0][-1] for c in curves)
        grid = np.linspace(0, xmax, 200)
        Y = np.array([np.interp(grid, x, y) for x, y in curves])
        m, s = Y.mean(0), Y.std(0)
        ax.plot(grid, m, color=color, label=f"{lab}  (n={len(curves)})")
        ax.fill_between(grid, m - s, m + s, color=color, alpha=0.2)
    ax.set_xlabel("training timesteps")
    ax.set_ylabel("mean episode reward")
    ax.legend(fontsize=8, loc="lower right")
    save(fig, "fig_learning_curve.pdf")


# ------------------------------------------------------- Fig 4: MDP / arquitetura
def fig_architecture():
    fig, ax = plt.subplots(figsize=(8.6, 4.3)); ax.axis("off")
    ax.set_xlim(0, 12); ax.set_ylim(0.6, 5.6)

    def box(cx, cy, w, h, text, fc):
        ax.add_patch(FancyBboxPatch((cx - w/2, cy - h/2), w, h,
                     boxstyle="round,pad=0.10", fc=fc, ec="black", lw=1.1))
        ax.text(cx, cy, text, ha="center", va="center", fontsize=9.5)

    def arr(p1, p2, style="-|>", ls="-"):
        ax.add_patch(FancyArrowPatch(p1, p2, arrowstyle=style, linestyle=ls,
                     mutation_scale=14, lw=1.1, color="black", shrinkA=1, shrinkB=1))

    def lab(x, y, t, va="bottom", ha="center"):
        ax.text(x, y, t, ha=ha, va=va, fontsize=8.3)

    # caixas (rótulos centrados; vãos largos para as setas)
    box(2.2, 4.4, 3.0, 1.2, "PPO agent\n(policy network)", "#cfe2f3")
    box(7.6, 4.4, 3.4, 1.2, "Gymnasium\nenvironment (MDP)", "#d9ead3")
    box(7.6, 1.8, 3.6, 1.1, "Unicorn Engine\n(RV32IMC emulation)", "#fce5cd")
    box(2.4, 1.8, 3.6, 1.1, "Exhaustive verifier\n" + r"(all $2^{32}$ inputs)", "#f4cccc")

    # agente <-> ambiente (vão x[3.7, 5.9]; rótulos acima/abaixo, fora das caixas)
    arr((3.7, 4.72), (5.9, 4.72))
    lab(4.8, 5.14, "action:\nnext instruction")
    arr((5.9, 4.08), (3.7, 4.08))
    lab(4.8, 3.66, "observation\n+ reward", va="top")

    # ambiente <-> emulador (vertical; rótulo à direita, em área vazia)
    arr((7.6, 3.8), (7.6, 2.35), style="<|-|>")
    lab(7.95, 3.05, "execute candidate;\nread registers", ha="left", va="center")

    # ambiente --> verificador (tracejado: só as soluções finais)
    arr((6.0, 3.9), (4.0, 2.36), ls="--")
    lab(2.4, 2.62, "final solutions", va="bottom")
    save(fig, "fig_architecture.pdf")


# ------------------------------------------------- Fig 5: fluxo da metodologia
def fig_method_flow():
    fig, ax = plt.subplots(figsize=(8.0, 6.4)); ax.axis("off")
    ax.set_xlim(0, 10); ax.set_ylim(1.1, 12.9)

    def box(cx, cy, w, h, text, fc):
        ax.add_patch(FancyBboxPatch((cx - w/2, cy - h/2), w, h,
                     boxstyle="round,pad=0.10", fc=fc, ec="black", lw=1.1))
        ax.text(cx, cy, text, ha="center", va="center", fontsize=9.3)

    def arr(p1, p2):
        ax.add_patch(FancyArrowPatch(p1, p2, arrowstyle="-|>",
                     mutation_scale=14, lw=1.1, color="black",
                     shrinkA=1, shrinkB=1))

    H = 1.3
    box(5.0, 12.0, 6.6, H, "Problem formulation\nReLU on RV32IMC, minimize code size (bytes)", "#cfe2f3")
    box(5.0, 10.1, 7.4, H, "Instruction inventory: 57 compressed instructions\n(encodings validated with Capstone and Unicorn)", "#d9ead3")
    box(2.7, 8.0, 3.9, H, "Exhaustive BFS oracle\n(full 57-instruction set)", "#fff2cc")
    box(7.3, 8.0, 3.9, H, "PPO agent, Gymnasium\nenvironment (16 instructions)", "#fce5cd")
    box(5.0, 6.0, 5.4, 1.0, "Probe-correct candidate kernels", "#eeeeee")
    box(5.0, 4.1, 6.4, H, "Exhaustive verification\n" + r"(all $2^{32}$ inputs, per precondition)", "#f4cccc")
    box(5.0, 2.0, 7.4, H, "Comparison: compiler baselines (GCC, Clang)\nand precondition-dependent size frontier", "#d9d2e9")

    arr((5.0, 11.35), (5.0, 10.75))
    arr((4.2, 9.45), (2.7, 8.65))
    arr((5.8, 9.45), (7.3, 8.65))
    arr((2.7, 7.35), (4.2, 6.50))
    arr((7.3, 7.35), (5.8, 6.50))
    arr((5.0, 5.50), (5.0, 4.75))
    arr((5.0, 3.45), (5.0, 2.65))
    save(fig, "fig_method_flow.pdf")


if __name__ == "__main__":
    fig_bytes()
    fig_frontier()
    fig_architecture()
    fig_learning()
    fig_method_flow()
    print("Figuras concluidas.")
