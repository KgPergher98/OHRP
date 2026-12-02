"""Figuras da v7 do paper (so o objetivo de variancia: S-OHRP, OHRP, HRP, RP, EW), em ingles.

  python figuras_v7.py <pasta analise-v7> <pasta images da v7>

Derivado do figuras.py da v4-v6. Grava PDF (fontes TrueType) e PNG de 300 dpi:
  fig1_sharpe_por_janela   Sharpe composto por janela
  fig3_mapa_de_efeitos     efeito do grafo setorial (S-OHRP - OHRP) em 5 medidas x 17 janelas
  fig4_tradeoffs           Sharpe contra volatilidade, turnover e SGI
  fig5_correlacoes         correlacao das series diarias
A fig2 da v6 (interacao grafo x objetivo) nao existe mais.
Cores: azul = grafo setorial (S-OHRP), laranja = grafo global (OHRP), cinza = benchmarks.
"""
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

ANA, OUT = sys.argv[1:3]
os.makedirs(OUT, exist_ok=True)
plt.rcParams.update({
    "pdf.fonttype": 42, "ps.fonttype": 42, "font.family": "DejaVu Sans", "font.size": 8.5,
    "axes.edgecolor": "#c3c2b7", "axes.linewidth": 0.8, "axes.labelcolor": "#0b0b0b",
    "xtick.color": "#52514e", "ytick.color": "#52514e", "axes.spines.top": False,
    "axes.spines.right": False, "axes.grid": True, "grid.color": "#e1e0d9", "grid.linewidth": 0.6,
    "legend.frameon": False, "savefig.dpi": 300, "savefig.bbox": "tight",
})
INK, INK2, MUTED = "#0b0b0b", "#52514e", "#898781"
EST = {  # nome no CSV -> (rotulo, cor, marcador, estilo de linha, preenchido)
    "SOHRPvol": ("S-OHRP", "#1c5cab", "o", "-", True),
    "OHRP": ("OHRP", "#b8461a", "s", "-", True),
    "HRP": ("HRP", "#52514e", "^", "-", True),
    "RP": ("RP", "#a9a8a2", "v", "-", True),
    "EW": ("EW", "#c3c2b7", "D", "-", True),
}
VAR = ["SOHRPvol", "OHRP"]
WLS = [0.2, 0.4, 0.6, 0.8, 1.0, 1.2, 1.4, 1.5, 1.6, 1.8, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0]
XWL = "estimation window length (years)"

med = pd.read_csv(os.path.join(ANA, "medidas_por_estrategia.csv"))
med = med[med.Strategy.isin(EST)]
comp = pd.read_csv(os.path.join(ANA, "testes_serie_composta.csv"))
wil = pd.read_csv(os.path.join(ANA, "wilcoxon_por_carteira.csv"))
cor = pd.read_csv(os.path.join(ANA, "correlacoes.csv"))


def pv(m):
    return med.pivot(index="WL", columns="Strategy", values=m)


def salva(fig, nome):
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(OUT, f"{nome}.{ext}"))
    plt.close(fig)


def marca(ax, s, x, y, **kw):
    rot, cor_, mk, ls, cheio = EST[s]
    ax.plot(x, y, color=cor_, ls=ls, lw=kw.get("lw", 1.6), marker=mk, ms=kw.get("ms", 5),
            mfc=cor_ if cheio else "white", mec=cor_, mew=1.2, zorder=kw.get("z", 3),
            label=rot, clip_on=False)


def separa_regimes(ax, topo):
    for x in (1.1, 2.25):
        ax.axvline(x, color="#c3c2b7", lw=0.8, zorder=1)
    for x, tx in ((0.6, "short"), (1.6, "medium"), (3.6, "long")):
        ax.text(x, topo, tx, ha="center", va="bottom", color=MUTED, fontsize=8)


# ---------------------------------------------------------------- Fig. 1
sr = pv("SR")
fig, ax = plt.subplots(figsize=(7.0, 3.4))
for s in ["EW", "RP", "HRP", "OHRP", "SOHRPvol"]:
    leve = s in ("RP", "EW")
    marca(ax, s, sr.index, sr[s], lw=1.0 if leve else 1.6, ms=3.5 if leve else 5,
          z=2 if s in ("HRP", "RP", "EW") else 3)
ax.axhline(0, color="#c3c2b7", lw=0.8)
ax.set_xlim(0.1, 5.1)
ax.set_ylim(0.0, 0.46)
separa_regimes(ax, 0.435)
ax.set_xlabel(XWL)
ax.set_ylabel("composed Sharpe ratio, net of 3 bps")
ax.set_xticks([0.2, 0.6, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0])
ax.set_xticklabels([f"{v:.1f}" for v in ax.get_xticks()])
fim = sr.loc[5.0, list(EST)].sort_values()
ys, ult = {}, -1
for s, v in fim.items():
    y = max(v, ult + 0.022)
    ys[s], ult = y, y
for s, y in ys.items():
    ax.text(5.17, y, EST[s][0], color=INK if s in VAR + ["HRP"] else INK2, va="center", fontsize=7.5)
    ax.plot([5.03, 5.14], [fim[s], y], color=EST[s][1], lw=0.6, clip_on=False)
salva(fig, "fig1_sharpe_por_janela")

# ---------------------------------------------------------------- Fig. 3: efeito do grafo por janela
A, B = "SOHRPvol", "OHRP"
MED = [("SR", 1, comp, "SR", "composed Sharpe ratio", "LW-HAC"),
       ("sigma_comp", -1, comp, "var", "composed volatility", "DM-HAC"),
       ("TO", -1, wil, "TO", "turnover", "Wilcoxon"),
       ("GI", -1, wil, "GI", "Gini index", "Wilcoxon"),
       ("SGI", -1, wil, "SGI", "Sectoral Gini index", "Wilcoxon")]


def q_de(df, metric, wl):
    g = df[(df.metric == metric) & (np.isclose(df.WL, wl))
           & (((df.A == A) & (df.B == B)) | ((df.A == B) & (df.B == A)))]
    return float(g.q.iloc[0])


Z, S, rot = [], [], []
for col, sinal, df, metric, nome, teste in MED:
    p = pv(col)
    ef = sinal * (p[A] - p[B]).values
    mx = np.nanmax(np.abs(ef))
    Z.append(ef / mx)
    S.append([q_de(df, metric, wl) < 0.05 for wl in WLS])
    rot.append(f"{nome} ({teste}), ±{mx:.3f}")
Z, S = np.array(Z), np.array(S)
cmap = LinearSegmentedColormap.from_list("div", ["#b8302f", "#e88b85", "#f0efec", "#86b6ef", "#1c5cab"])
fig, ax = plt.subplots(figsize=(7.0, 2.2))
ax.imshow(Z, cmap=cmap, vmin=-1, vmax=1, aspect="auto")
yy, xx = np.nonzero(S)
ax.scatter(xx, yy, s=9, color=INK, zorder=3)
ax.set_xticks(range(len(WLS)))
ax.set_xticklabels([f"{w:.1f}" for w in WLS], fontsize=7.5)
ax.set_yticks(range(len(rot)))
ax.set_yticklabels(rot, fontsize=7.5)
ax.grid(False)
for sp in ax.spines.values():
    sp.set_visible(False)
for i in range(1, len(MED)):
    ax.axhline(i - 0.5, color="white", lw=2)
for x in (4.5, 10.5):
    ax.axvline(x, color="white", lw=1.5)
ax.set_xlabel(XWL)
ax.tick_params(length=0)
cax = fig.add_axes([0.13, -0.12, 0.45, 0.05])
cb = fig.colorbar(plt.cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(-1, 1)), cax=cax, orientation="horizontal")
cb.set_ticks([-1, 0, 1])
cb.set_ticklabels(["unfavourable to S-OHRP", "0", "favourable"])
cb.outline.set_visible(False)
fig.text(0.62, -0.10, "●  significant at 5% after Benjamini–Hochberg", fontsize=7.5, color=INK, va="center")
salva(fig, "fig3_mapa_de_efeitos")

# ---------------------------------------------------------------- Fig. 4: trade-offs
fig, axs = plt.subplots(1, 3, figsize=(7.0, 2.8), sharey=True)
for ax, (col, nome) in zip(axs, (("sigma_comp", "composed volatility"),
                                  ("TO", "turnover per rebalancing"),
                                  ("SGI", "SGI (sectoral concentration)"))):
    x, y = pv(col), sr
    for s in EST:
        _, cor_, mk, _, cheio = EST[s]
        qx, qy = x[s].quantile([0.25, 0.75]), y[s].quantile([0.25, 0.75])
        ax.plot(qx.values, [y[s].mean()] * 2, color=cor_, lw=1, zorder=2)
        ax.plot([x[s].mean()] * 2, qy.values, color=cor_, lw=1, zorder=2)
        ax.plot(x[s].mean(), y[s].mean(), marker=mk, ms=6, mfc=cor_ if cheio else "white", mec=cor_,
                mew=1.3, ls="", zorder=3)
    ax.set_xlabel(nome)
for s in EST:
    axs[1].annotate(EST[s][0], (pv("TO")[s].mean(), sr[s].mean()), xytext=(5, 3), textcoords="offset points",
                    fontsize=7, color=INK)
axs[0].set_ylabel("composed Sharpe ratio")
salva(fig, "fig4_tradeoffs")

# ---------------------------------------------------------------- Fig. 5: correlacoes
ORD = list(EST)
n = len(ORD)
M = np.full((n, n), np.nan)
media = cor.groupby(["A", "B"]).rho.mean()
for (a, b), v in media.items():
    i, j = ORD.index(a), ORD.index(b)
    M[max(i, j), min(i, j)] = v
fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.0, 2.8), gridspec_kw={"width_ratios": [1, 1.35]})
seq = LinearSegmentedColormap.from_list("seq", ["#cde2fb", "#6da7ec", "#1c5cab", "#0d366b"])
a1.imshow(np.ma.masked_invalid(M[1:, :-1]), cmap=seq, vmin=0.85, vmax=1.0)
for i in range(n):
    for j in range(i):
        a1.text(j, i - 1, f"{M[i, j]:.2f}", ha="center", va="center", fontsize=7,
                color="white" if M[i, j] > 0.95 else INK)
a1.set_xticks(range(n - 1))
a1.set_xticklabels([EST[s][0] for s in ORD[:-1]], rotation=45, ha="right", fontsize=7)
a1.set_yticks(range(n - 1))
a1.set_yticklabels([EST[s][0] for s in ORD[1:]], fontsize=7)
a1.grid(False)
a1.tick_params(length=0)
for sp in a1.spines.values():
    sp.set_visible(False)
a1.set_title("mean over the 17 windows", fontsize=8.5, loc="left")
PARES = [("SOHRPvol", "OHRP", "S-OHRP × OHRP", "#1baf7a", "o", "-"),
         ("SOHRPvol", "HRP", "S-OHRP × HRP", EST["SOHRPvol"][1], "s", "-"),
         ("OHRP", "HRP", "OHRP × HRP", EST["OHRP"][1], "^", "-"),
         ("HRP", "EW", "HRP × EW", EST["HRP"][1], None, ":")]
for a, b, nome, c, mk, ls in PARES:
    g = cor[((cor.A == a) & (cor.B == b)) | ((cor.A == b) & (cor.B == a))].sort_values("WL")
    a2.plot(g.WL, g.rho, color=c, marker=mk, ms=3.5, lw=1.4 if mk else 1, ls=ls)
    a2.text(5.12, g.rho.iloc[-1], nome, color=INK if mk else INK2, fontsize=7, va="center")
a2.set_xlim(0.1, 5.05)
a2.set_xlabel(XWL)
a2.set_ylabel("correlation of daily returns")
a2.set_title("by window length", fontsize=8.5, loc="left")
fig.tight_layout()
salva(fig, "fig5_correlacoes")
print("figuras gravadas em", OUT)
