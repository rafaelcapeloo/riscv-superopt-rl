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
    ax.set_title("ReLU microkernel code size (RV32IMC)")
    save(fig, "fig_bytes_comparison.pdf")


# -------------------------------------------------- Fig 2: precondition frontier
def fig_frontier():
    fig, ax = plt.subplots(figsize=(7.0, 3.4))
    scen = ["No assumption\n(general function)",
            "Domain excludes INT_MIN\n(int8/int16 activations)",
            "Scratch register = -1\n(complement form)"]
    sizes = [8, 6, 6]
    cols = [C_OPT, C_GOOD, C_GOOD]
    bars = ax.barh(scen, sizes, color=cols, edgecolor="black", linewidth=0.6)
    for b, v in zip(bars, sizes):
        ax.text(v + 0.1, b.get_y() + b.get_height()/2, f"{v} B", va="center", fontsize=10)
    ax.set_xlim(0, 9)
    ax.invert_yaxis()
    ax.set_xlabel("minimum proven-correct code size (bytes)")
    ax.set_title("Precondition-dependent code-size frontier for ReLU")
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
    ax.set_title("PPO learning curves (mean ± std over seeds)")
    ax.legend(fontsize=8, loc="lower right")
    save(fig, "fig_learning_curve.pdf")


# ------------------------------------------------------- Fig 4: MDP / arquitetura
def fig_architecture():
    fig, ax = plt.subplots(figsize=(7.4, 3.6)); ax.axis("off")
    ax.set_xlim(0, 10); ax.set_ylim(0, 5)

    def box(x, y, w, h, text, fc):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.08",
                     fc=fc, ec="black", lw=1.0))
        ax.text(x + w/2, y + h/2, text, ha="center", va="center", fontsize=9)

    def arrow(x1, y1, x2, y2, text="", off=0.18):
        ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2),
                     arrowstyle="-|>", mutation_scale=12, lw=1.0, color="black"))
        if text:
            ax.text((x1+x2)/2, (y1+y2)/2 + off, text, ha="center", fontsize=7.5)

    box(0.3, 2.0, 2.1, 1.2, "PPO agent\n(policy network)", "#cfe2f3")
    box(3.2, 2.0, 2.3, 1.2, "Gymnasium\nenvironment (MDP)", "#d9ead3")
    box(6.4, 2.9, 3.2, 1.0, "Unicorn Engine\nRV32IMC emulation", "#fce5cd")
    box(6.4, 0.9, 3.2, 1.0, "Exhaustive verifier\n(all 2^32 inputs)", "#f4cccc")

    arrow(2.4, 2.9, 3.2, 2.9, "action = next\ninstruction", 0.28)
    arrow(3.2, 2.3, 2.4, 2.3, "obs (reg state)\n+ reward", -0.45)
    arrow(5.5, 2.8, 6.4, 3.2, "run bytes", 0.18)
    arrow(6.4, 3.2, 5.5, 2.6, "registers", -0.30)
    ax.text(5.0, 0.2, "training reward uses probe set; final solution proved over all 2^32",
            ha="center", fontsize=7.5, style="italic", color=C_GREY)
    save(fig, "fig_architecture.pdf")


if __name__ == "__main__":
    fig_bytes()
    fig_frontier()
    fig_architecture()
    fig_learning()
    print("Figuras concluidas.")
