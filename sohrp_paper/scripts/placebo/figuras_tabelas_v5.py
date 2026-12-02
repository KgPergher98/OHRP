"""Figuras e tabelas novas do paper v5 (placebo de setores e retornos acumulados), em ingles.

  python -I figuras_tabelas_v5.py <rodada-2026-10-26> <clone OHRP> <pasta v5>

Le:
  <rodada>/placebo/analise/dose_resposta.csv     (dose_resposta.py)
  <rodada>/scripts/placebo/particoes/*.csv, resumo.csv   (gera_particoes.py)
  <rodada>/results/ExperimentoPaper_Ts_WL_*.csv  (rodada real)
Grava em <v5>/images: fig6_partitions, fig7_placebo_dose_response, fig8_cumulative_returns (PDF e PNG)
e em <v5>/tables: tab3-partitions.tex, tab4-placebo.tex.

Mesma paleta do figuras.py: azul escuro/cheio = objetivo de Sharpe (S-OHRP_SR), azul claro/vazado =
variancia (S-OHRP), laranja = grafo global, cinza = benchmarks.
"""
import contextlib
import io
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import wilcoxon  # noqa: E402

ROD, CLONE, V5 = sys.argv[1:4]
IMG, TAB = os.path.join(V5, "images"), os.path.join(V5, "tables")
os.makedirs(IMG, exist_ok=True)
os.makedirs(TAB, exist_ok=True)
plt.rcParams.update({
    "pdf.fonttype": 42, "ps.fonttype": 42, "font.family": "DejaVu Sans", "font.size": 8.5,
    "axes.edgecolor": "#c3c2b7", "axes.linewidth": 0.8, "axes.labelcolor": "#0b0b0b",
    "xtick.color": "#52514e", "ytick.color": "#52514e", "axes.spines.top": False,
    "axes.spines.right": False, "axes.grid": True, "grid.color": "#e1e0d9", "grid.linewidth": 0.6,
    "legend.frameon": False, "savefig.dpi": 300, "savefig.bbox": "tight",
})
INK2, MUTED = "#52514e", "#898781"
EST = {
    "SOHRP": ("S-OHRP$_{SR}$", "#1c5cab", "o", "-", True),
    "SOHRPvol": ("S-OHRP", "#6da7ec", "s", "--", False),
    "OHRPsr": ("OHRP$_{SR}$", "#b8461a", "o", "-", True),
    "OHRP": ("OHRP", "#f0956a", "s", "--", False),
    "HRP": ("HRP", "#52514e", "^", "-", True),
    "RP": ("RP", "#a9a8a2", "v", "-", True),
    "EW": ("EW", "#c3c2b7", "D", "-", True),
}
PART = ["real", "D25", "D50", "D75", "P1", "P2", "P3", "O1", "O2", "O3"]


def salva(fig, nome):
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(IMG, f"{nome}.{ext}"))
    plt.close(fig)


# ---------------------------------------------------------------- particoes
PL = os.path.join(ROD, "scripts", "placebo", "particoes")
resumo = pd.read_csv(os.path.join(PL, "resumo.csv")).set_index("particao")
cwd = os.getcwd()
os.chdir(CLONE)
sys.path.insert(0, CLONE)
src = open("simulationFund.py", encoding="utf-8").read()
src = src[: src.index("def calculateData")]
ns = {"__name__": "v5"}
with contextlib.redirect_stdout(io.StringIO()):
    exec(compile(src, "simulationFund.py", "exec"), ns)
os.chdir(cwd)
real = ns["sectoralLabels"].label
EN_SETOR = {"Consumo Cíclico": "Cons. discretionary", "Financeiro": "Financials",
            "Bens Industriais": "Industrials", "Utilidade Pública": "Utilities",
            "Materiais Básicos": "Basic materials", "Consumo não Cíclico": "Cons. staples",
            "Saúde": "Health care", "Petróleo, Gás e Biocombustíveis": "Oil, gas & biofuels",
            "Tecnologia da Informação": "Information tech.", "Comunicações": "Communications"}
ordem = real.value_counts().index.tolist()


def rotulos(p):
    if p == "real":
        return real
    if p.startswith("P"):
        r = real.values.copy()
        np.random.default_rng(int(p[1:])).shuffle(r)  # mesma construcao do rodar_placebo.py
        return pd.Series(r, index=real.index)
    return pd.read_csv(os.path.join(PL, f"{p}.csv"), index_col="ticker").label.reindex(real.index)


# fig6: tabela de contingencia setor real x bloco atribuido, para quatro particoes
fig, axs = plt.subplots(2, 2, figsize=(8.2, 8.0), sharey=True)
for ax, (p, tit) in zip(axs.flat, [("real", "EX: exchange sectors"), ("D50", "D50: 50% relabelled"),
                                   ("P1", "P1: random permutation"), ("O1", "O1: orthogonal")]):
    f = rotulos(p)
    ct = pd.crosstab(real, f).reindex(index=ordem, columns=ordem, fill_value=0)
    ax.imshow(ct.values, cmap="Blues", vmin=0, vmax=20, aspect="equal")
    for i in range(ct.shape[0]):
        for j in range(ct.shape[1]):
            v = ct.values[i, j]
            if v:
                ax.text(j, i, str(v), ha="center", va="center", fontsize=7,
                        color="white" if v > 12 else INK2)
    frac = resumo.loc["P0" if p == "real" else p, "I_frac_real"]
    ax.set_title(f"{tit}\nsector information kept: {frac:.0%}", fontsize=9)
    ax.set_xticks(range(10))
    ax.set_xticklabels(range(1, 11), fontsize=7.5)
    ax.set_xlabel("block assigned to the stock", fontsize=8)
    ax.grid(False)
for ax in axs[:, 0]:
    ax.set_yticks(range(10))
    ax.set_yticklabels([f"{i + 1} {EN_SETOR[s]}" for i, s in enumerate(ordem)], fontsize=7.5)
    ax.set_ylabel("true exchange sector", fontsize=8)
fig.tight_layout()
salva(fig, "fig6_partitions")

# tab3: as particoes
DESC = {"P0": ("EX", "official exchange classification"),
        "D25": ("D25", "dial, 25\\,\\%"),
        "D50": ("D50", "dial, 50\\,\\%"), "D75": ("D75", "dial, 75\\,\\%"),
        "P1": ("P1", "random permutation, seed 1"), "P2": ("P2", "seed 2"), "P3": ("P3", "seed 3"),
        "O1": ("O1", "orthogonal, seed 101"),
        "O2": ("O2", "seed 102"), "O3": ("O3", "seed 103")}
lin = []
for k in ["P0", "D25", "D50", "D75", "P1", "P2", "P3", "O1", "O2", "O3"]:
    r = resumo.loc[k]
    nome, d = DESC[k]
    lin.append(f"{nome} & {d} & {100 * r.pct_setor_trocado:.1f} & {r.I_media:.2f} & "
               f"{r.I_p5:.2f}--{r.I_p95:.2f} & {r.I_frac_real:.3f} \\\\")
    if k in ("P0", "D75", "P3"):
        lin.append("\\midrule")
open(os.path.join(TAB, "tab3-partitions.tex"), "w", encoding="utf-8").write(r"""\begin{table}[htbp]
\centering
\caption{Partitions used in the placebo study. All keep the ten sector sizes of the exchange
classification, EX (41, 21, 20, 18, 15, 14, 11, 9, 6 and 3 stocks). Relabelled: share of the 158 stocks
whose block differs from their exchange sector. $I$: mutual information between the partition and the exchange
sectors, in bits, computed at each rebalancing date over the stocks eligible on that date and averaged
over the $17\times89$ dates (5th--95th percentile across dates). Last column: $I$ as a fraction of the
mean entropy of the exchange classification on the same dates (3.04 bits).}
\label{tab:partitions}
\footnotesize
\setlength{\tabcolsep}{4pt}
\begin{tabular}{llrrcr}
\toprule
 & & Relabelled & $I$ & $I$ range & \\
Partition & Construction & (\%) & (bits) & (p5--p95) & $I/H_{\mathrm{EX}}$ \\
\midrule
""" + "\n".join(lin[:-1] if lin[-1] == "\\midrule" else lin) + r"""
\bottomrule
\end{tabular}
\end{table}
""")

# ---------------------------------------------------------------- dose-resposta
dr = pd.read_csv(os.path.join(ROD, "placebo", "analise", "dose_resposta.csv"))
wcols = [c for c in dr.columns if c.startswith("WL_")]
OBJ = {"Sharpe": "SOHRP", "variância": "SOHRPvol"}
fig, axs = plt.subplots(2, 2, figsize=(8.0, 6.6), sharex=True)
TIT = {"TO": "turnover", "GI": "asset Gini index", "SGI": "Sectoral Gini index",
       "SR": "composed Sharpe ratio, medium regime"}
for ax, m in zip(axs.flat, ["TO", "GI", "SGI", "SR"]):
    for obj, s in OBJ.items():
        lab, cor, mk, ls, cheio = EST[s]
        g = dr[(dr.objetivo == obj) & (dr.medida == m)].sort_values("x")
        y = g.media_medio if m == "SR" else g.media
        if m != "SR":
            q = g[wcols].quantile([0.25, 0.75], axis=1).T
            ax.vlines(g.x, q[0.25], q[0.75], color=cor, alpha=0.35, lw=2.2)
        ax.plot(g.x, y, ls, color=cor, lw=1, alpha=0.7)
        ax.plot(g.x, y, mk, color=cor, ms=5, mfc=cor if cheio else "white", mew=1.2,
                label=f"{lab} (vs {EST['OHRPsr' if s == 'SOHRP' else 'OHRP'][0]})")
        r = g[g.particao == "real"]
        ax.plot(r.x, r.media_medio if m == "SR" else r.media, "o", ms=10, mfc="none", mec=cor, mew=1.2)
    ax.axhline(0, color=MUTED, lw=0.8)
    ax.set_title(TIT[m], fontsize=9, pad=14)
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0])
    top = ax.secondary_xaxis("top")
    top.set_xticks([0.044, 0.195, 0.294, 0.459, 0.693, 1.0])
    top.set_xticklabels(["O", "P", "D75", "D50", "D25", "EX"], fontsize=7)
    top.tick_params(length=2, pad=1)
for ax in axs[1, :]:
    ax.set_xlabel("sector information in the partition ($I/H_{\\mathrm{EX}}$)", fontsize=8)
for ax in axs[:, 0]:
    ax.set_ylabel("block-graph variant $-$ global-graph variant", fontsize=8)
axs[0, 0].legend(fontsize=7.5, loc="lower right")
fig.tight_layout()
salva(fig, "fig7_placebo_dose_response")

# tab4: efeito do grafo por particao e real x ortogonal
MED = [("TO", "Turnover", False), ("GI", "Gini index", False), ("SGI", "Sectoral Gini index", False),
       ("sigma_comp", "Volatility (composed)", False), ("SR", "Sharpe ratio (composed)", True),
       ("SR_medio", "Sharpe ratio, medium regime", True)]
MEDIO = [c for c in wcols if 1.0 < float(c[3:]) <= 2.0]
linhas = []
for obj, s, glob_ in (("variância", "SOHRPvol", "OHRP"), ("Sharpe", "SOHRP", "OHRPsr")):
    nome_obj = "variance" if obj == "variância" else "Sharpe ratio"
    TEX = {"SOHRPvol": "S-OHRP", "SOHRP": "S-OHRP$_{\\text{SR}}$", "OHRP": "OHRP",
           "OHRPsr": "OHRP$_{\\text{SR}}$"}
    linhas.append("\\multicolumn{10}{l}{\\emph{Objective: " + nome_obj + "} (" + TEX[s]
                  + " graph variants $-$ " + TEX[glob_] + ")} \\\\")
    for m, nome, maior in MED:
        mm = "SR" if m == "SR_medio" else m
        g = dr[(dr.objetivo == obj) & (dr.medida == mm)].set_index("particao")
        cols = MEDIO if m == "SR_medio" else wcols
        v = g[cols].astype(float).mean(axis=1)
        orto = g.loc[["O1", "O2", "O3"], cols].astype(float).mean()
        d = g.loc["real", cols].astype(float) - orto
        sinal = 1 if maior else -1
        melhor = int((sinal * d > 0).sum())
        p = wilcoxon(d.values).pvalue if len(d) > 5 else np.nan
        f3 = lambda x: ("0.000" if abs(x) < 5e-4 else f"{x:+.3f}".replace("-", "$-$"))  # noqa: E731
        ps = "--" if np.isnan(p) else (f"{p:.3f}" if p >= 0.001 else "$<$0.001")
        linhas.append(f"{nome} & {f3(v['real'])} & {f3(v['D25'])} & {f3(v['D50'])} & {f3(v['D75'])} & "
                      f"{f3(v[['P1', 'P2', 'P3']].mean())} & {f3(v[['O1', 'O2', 'O3']].mean())} & "
                      f"{f3(d.mean())} & {melhor}/{len(cols)} & {ps} \\\\")
    linhas.append("\\midrule")
open(os.path.join(TAB, "tab4-placebo.tex"), "w", encoding="utf-8").write(r"""\begin{sidewaystable}
\centering
\caption{Effect of the block-constrained graph under each partition of Table~\ref{tab:partitions}:
mean over the 17 windows (medium regime: the 6 windows from 1.2 to 2.0 years) of the measure of the
block-graph variant minus that of the global-graph variant with the same objective. Turnover, Gini
and Sectoral Gini index: means over the 89 portfolios of each window; volatility and Sharpe ratio:
composed series. P and O: means of the three random and the three orthogonal partitions. Last three
columns: EX minus orthogonal, the number of windows in which the EX partition is more favourable
(higher Sharpe ratio, lower otherwise), and the $p$-value of a Wilcoxon signed-rank test over the
windows, which overstates the evidence because the windows overlap (Section~\ref{subsec:tests}).}
\label{tab:placebo}
\small
\setlength{\tabcolsep}{4pt}
\begin{tabular}{lrrrrrrrrr}
\toprule
 & \multicolumn{6}{c}{effect of the block graph, by partition} & \multicolumn{3}{c}{EX $-$ orthogonal} \\
\cmidrule(lr){2-7}\cmidrule(lr){8-10}
Measure & EX & D25 & D50 & D75 & P & O & mean & EX better & $p$ \\
\midrule
""" + "\n".join(linhas[:-1]) + r"""
\bottomrule
\end{tabular}
\end{sidewaystable}
""")

# ---------------------------------------------------------------- retornos acumulados
fig, axs = plt.subplots(2, 2, figsize=(7.2, 5.4), sharey=True)
for ax, wl, reg in zip(axs.flat, [0.6, 1.2, 1.5, 3.0], ["short", "medium", "medium", "long"]):
    ts = pd.read_csv(os.path.join(ROD, "results", f"ExperimentoPaper_Ts_WL_{wl:.2f}.csv"),
                     index_col=0, parse_dates=True)
    for s in ["EW", "RP", "HRP", "OHRP", "OHRPsr", "SOHRPvol", "SOHRP"]:
        lab, cor, mk, ls, cheio = EST[s]
        acc = (1 + ts[f"Returns with Cost {s}"].fillna(0)).cumprod()
        ax.plot(acc.index, acc.values, ls, color=cor, lw=1.4 if s in ("SOHRP", "OHRPsr") else 1.0, label=lab)
    ax.set_yscale("log")
    ax.set_title(f"WL = {wl} years ({reg} regime)", fontsize=8.5, pad=4)
    ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
for ax in axs[:, 0]:
    ax.set_ylabel("growth of 1 (log scale)", fontsize=7.5)
axs[0, 0].legend(fontsize=6.8, ncol=2, handlelength=1.6, columnspacing=0.8, loc="upper left")
fig.tight_layout()
salva(fig, "fig8_cumulative_returns")
print("ok")
