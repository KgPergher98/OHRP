"""Placebo e retornos acumulados da v7 do paper (so o objetivo de variancia), em ingles.

  python placebo_v7.py <rodada-2026-10-26> <pasta v7>

Derivado do placebo/figuras_tabelas_v5.py. Le placebo/analise/dose_resposta.csv e
results/ExperimentoPaper_Ts_WL_*.csv. Grava:
  images/fig7_placebo_dose_response  efeito do grafo em blocos contra I/H_EX, 5 medidas
  images/fig8_cumulative_returns     crescimento de 1, quatro janelas, 5 estrategias
  tables/tab4-placebo.tex            efeito do grafo por particao e EX - ortogonal
A fig6 e a tab3 (particoes) nao dependem do objetivo e ficam as da v6.
"""
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import wilcoxon  # noqa: E402

ROD, V7 = sys.argv[1:3]
IMG, TAB = os.path.join(V7, "images"), os.path.join(V7, "tables")
plt.rcParams.update({
    "pdf.fonttype": 42, "ps.fonttype": 42, "font.family": "DejaVu Sans", "font.size": 8.5,
    "axes.edgecolor": "#c3c2b7", "axes.linewidth": 0.8, "axes.labelcolor": "#0b0b0b",
    "xtick.color": "#52514e", "ytick.color": "#52514e", "axes.spines.top": False,
    "axes.spines.right": False, "axes.grid": True, "grid.color": "#e1e0d9", "grid.linewidth": 0.6,
    "legend.frameon": False, "savefig.dpi": 300, "savefig.bbox": "tight",
})
MUTED = "#898781"
EST = {
    "SOHRPvol": ("S-OHRP", "#1c5cab", "o", "-", True),
    "OHRP": ("OHRP", "#b8461a", "s", "-", True),
    "HRP": ("HRP", "#52514e", "^", "-", True),
    "RP": ("RP", "#a9a8a2", "v", "-", True),
    "EW": ("EW", "#c3c2b7", "D", "-", True),
}


def salva(fig, nome):
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(IMG, f"{nome}.{ext}"))
    plt.close(fig)


dr = pd.read_csv(os.path.join(ROD, "placebo", "analise", "dose_resposta.csv"))
dr = dr[dr.objetivo == "variância"]
wcols = [c for c in dr.columns if c.startswith("WL_")]

# ---------------------------------------------------------------- Fig. 7: dose-resposta
TIT = {"TO": "turnover", "GI": "Gini index", "SGI": "Sectoral Gini index",
       "sigma_comp": "composed volatility", "SR": "composed Sharpe ratio"}
cor = EST["SOHRPvol"][1]
fig, axs = plt.subplots(2, 3, figsize=(8.0, 5.4), sharex=True)
for ax, m in zip(axs.flat, TIT):
    g = dr[dr.medida == m].sort_values("x")
    q = g[wcols].quantile([0.25, 0.75], axis=1).T
    ax.vlines(g.x, q[0.25], q[0.75], color=cor, alpha=0.35, lw=2.2)
    ax.plot(g.x, g.media, "-", color=cor, lw=1, alpha=0.7)
    ax.plot(g.x, g.media, "o", color=cor, ms=5)
    r = g[g.particao == "real"]
    ax.plot(r.x, r.media, "o", ms=10, mfc="none", mec=cor, mew=1.2)
    ax.axhline(0, color=MUTED, lw=0.8)
    ax.set_title(TIT[m], fontsize=9, pad=14)
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0])
    top = ax.secondary_xaxis("top")
    top.set_xticks([0.044, 0.195, 0.294, 0.459, 0.693, 1.0])
    top.set_xticklabels(["O", "P", "D75", "D50", "D25", "EX"], fontsize=7)
    top.tick_params(length=2, pad=1)
axs[1, 2].axis("off")
for ax in (axs[1, 0], axs[1, 1]):
    ax.set_xlabel("sector information in the partition ($I/H_{\\mathrm{EX}}$)", fontsize=8)
axs[0, 2].set_xlabel("$I/H_{\\mathrm{EX}}$", fontsize=8)
axs[0, 2].xaxis.set_tick_params(labelbottom=True)
for ax in axs[:, 0]:
    ax.set_ylabel("block-graph S-OHRP $-$ OHRP", fontsize=8)
fig.tight_layout()
salva(fig, "fig7_placebo_dose_response")

# ---------------------------------------------------------------- Tab. 4
MED = [("TO", "Turnover", False), ("GI", "Gini index", False), ("SGI", "Sectoral Gini index", False),
       ("sigma_comp", "Volatility (composed)", False), ("SR", "Sharpe ratio (composed)", True)]
# D3 (2026-11-28): a linha do Sharpe no regime medio saiu (recorte post hoc, 6 janelas sobrepostas).


def f3(x):
    return "0.000" if abs(x) < 5e-4 else f"{x:+.3f}".replace("-", "$-$")


linhas = []
for m, nome, maior in MED:
    cols = wcols
    g = dr[dr.medida == m].set_index("particao")
    v = g[cols].astype(float).mean(axis=1)
    orto = g.loc[["O1", "O2", "O3"], cols].astype(float).mean()
    d = g.loc["real", cols].astype(float) - orto
    melhor = int(((1 if maior else -1) * d > 0).sum())
    p = wilcoxon(d.values).pvalue
    ps = f"{p:.3f}" if p >= 0.001 else "$<$0.001"
    linhas.append(f"{nome} & {f3(v['real'])} & {f3(v['D25'])} & {f3(v['D50'])} & {f3(v['D75'])} & "
                  f"{f3(v[['P1', 'P2', 'P3']].mean())} & {f3(v[['O1', 'O2', 'O3']].mean())} & "
                  f"{f3(d.mean())} & {melhor}/{len(cols)} & {ps} \\\\")
open(os.path.join(TAB, "tab4-placebo.tex"), "w", encoding="utf-8").write(r"""\begin{table}[htbp]
\centering
\caption{Effect of the block-constrained graph under each partition of Table~\ref{tab:partitions}:
mean over the 17 windows of the measure of S-OHRP with the partition minus that of OHRP. Turnover,
Gini and Sectoral Gini index: means over the 89 portfolios of each window; volatility and Sharpe
ratio: composed series. P and O: means of the three random and the three orthogonal partitions.
Last three columns: EX minus orthogonal, the number of windows in which the EX partition is more
favourable (higher Sharpe ratio, lower otherwise), and the $p$-value of a Wilcoxon signed-rank test
over the windows, which overstates the evidence because the windows overlap
(Section~\ref{subsec:tests}).}
\label{tab:placebo}
\footnotesize
\setlength{\tabcolsep}{2pt}
\begin{tabular}{lrrrrrrrrr}
\toprule
 & \multicolumn{6}{c}{effect of the block graph, by partition} & \multicolumn{3}{c}{EX $-$ orthogonal} \\
\cmidrule(lr){2-7}\cmidrule(lr){8-10}
Measure & EX & D25 & D50 & D75 & P & O & mean & EX better & $p$ \\
\midrule
""" + "\n".join(linhas) + r"""
\bottomrule
\end{tabular}
\end{table}
""")

# ---------------------------------------------------------------- Fig. 8: retornos acumulados
fig, axs = plt.subplots(2, 2, figsize=(7.2, 5.4), sharey=True)
for ax, wl, reg in zip(axs.flat, [0.6, 1.2, 1.5, 3.0], ["short", "medium", "medium", "long"]):
    ts = pd.read_csv(os.path.join(ROD, "results", f"ExperimentoPaper_Ts_WL_{wl:.2f}.csv"),
                     index_col=0, parse_dates=True)
    for s in ["EW", "RP", "HRP", "OHRP", "SOHRPvol"]:
        lab, c, _, ls, _ = EST[s]
        acc = (1 + ts[f"Returns with Cost {s}"].fillna(0)).cumprod()
        ax.plot(acc.index, acc.values, ls, color=c, lw=1.4 if s in ("SOHRPvol", "OHRP") else 1.0, label=lab)
    ax.set_yscale("log")
    ax.set_title(f"WL = {wl} years ({reg} regime)", fontsize=8.5, pad=4)
    ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
for ax in axs[:, 0]:
    ax.set_ylabel("growth of 1 (log scale)", fontsize=7.5)
axs[0, 0].legend(fontsize=6.8, ncol=2, handlelength=1.6, columnspacing=0.8, loc="upper left")
fig.tight_layout()
salva(fig, "fig8_cumulative_returns")

# numeros para a prosa
tt = pd.read_csv(os.path.join(ROD, "placebo", "analise", "dose_testes.csv"))
print(tt[tt.objetivo == "variância"].round(4).to_string(index=False))
print("ok")
