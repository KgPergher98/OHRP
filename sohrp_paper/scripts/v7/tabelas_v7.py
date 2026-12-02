"""Tabelas LaTeX da v7 do paper: so o objetivo de variancia (S-OHRP, OHRP e os tres benchmarks).

  python tabelas_v7.py <pasta analise-v7> <pasta de saida das tabelas>

Gera:
  tab1-regimes.tex      medidas por estrategia: SR composto por regime e medias nas 17 janelas
  tab2-graph-effect.tex efeito do grafo setorial (S-OHRP - OHRP): efeito medio e janelas significativas (BH)
  tabA1-sr-por-wl.tex   SR composto por janela e estrategia (apendice)
Ja sai no formato que cabe no sn-jnl (o ajuste a mao da v5/v6 nao e mais necessario).
"""
import os
import sys

import numpy as np
import pandas as pd

ANA, OUT = sys.argv[1:3]
os.makedirs(OUT, exist_ok=True)
S = ["SOHRPvol", "OHRP", "HRP", "RP", "EW"]
med = pd.read_csv(os.path.join(ANA, "medidas_por_estrategia.csv"))
med = med[med.Strategy.isin(S)]
comp = pd.read_csv(os.path.join(ANA, "testes_serie_composta.csv"))
wil = pd.read_csv(os.path.join(ANA, "wilcoxon_por_carteira.csv"))

ROT = {"SOHRPvol": "S-OHRP", "OHRP": "OHRP", "HRP": "HRP", "RP": "RP", "EW": "EW"}
GRAFO = {"SOHRPvol": "sectoral", "OHRP": "global"}
REG = [("short", lambda w: w <= 1.0), ("medium", lambda w: (w > 1.0) & (w <= 2.0)),
       ("long", lambda w: w > 2.0), ("all", lambda w: w > 0)]


def pv(m):
    return med.pivot(index="WL", columns="Strategy", values=m)[S]


def f3(v):
    return f"{v:.3f}".replace("-", "$-$")


def negrito(vals, maior=True):
    alvo = max(vals) if maior else min(vals)
    return [f"\\textbf{{{f3(v)}}}" if np.isclose(v, alvo) else f3(v) for v in vals]


# ---------------------------------------------------------------- Tabela 1
sr = pv("SR")
cols_reg = {n: negrito(list(sr[f(sr.index)].mean()), True) for n, f in REG}
OUTRAS = [("sigma_comp", False), ("DD", True), ("TO", False), ("SGI", False), ("GI", False)]
cols_out = {c: negrito(list(pv(c).mean()), m) for c, m in OUTRAS}
linhas = []
for i, s in enumerate(S):
    cel = [cols_reg[n][i] for n, _ in REG] + [cols_out[c][i] for c, _ in OUTRAS]
    linhas.append(f"{ROT[s]} & {GRAFO.get(s, '--')} & " + " & ".join(cel) + " \\\\")
    if s == "OHRP":
        linhas.append("\\midrule")
open(os.path.join(OUT, "tab1-regimes.tex"), "w", encoding="utf-8").write(r"""\begin{table}[htbp]
\centering
\caption{Out-of-sample measures by strategy, net of 3\,bps transaction costs. Composed Sharpe
ratio (SR) averaged over the windows of each regime: short windows ($\mathrm{WL}\in[0.2,1.0]$),
medium windows ($\mathrm{WL}\in[1.2,2.0]$) and long windows ($\mathrm{WL}\in[2.5,5.0]$). The remaining measures averaged over all 17
windows are the composed volatility $\sigma$ and maximum drawdown DD, the per-portfolio turnover TO,
Sectoral Gini index SGI and Gini index GI (means over the 89 portfolios). Best value per column in
bold.}
\label{tab:regimes}
\footnotesize
\setlength{\tabcolsep}{3pt}
\begin{tabular}{llrrrrrrrrr}
\toprule
 & & \multicolumn{4}{c}{SR (composed)} & \multicolumn{5}{c}{all 17 windows} \\
\cmidrule(lr){3-6}\cmidrule(lr){7-11}
Strategy & graph & short & medium & long & all & $\sigma$ & DD & TO & SGI & GI \\
\midrule
""" + "\n".join(linhas) + r"""
\bottomrule
\end{tabular}
\end{table}
""")

# ---------------------------------------------------------------- Tabela 2
A, B = "SOHRPvol", "OHRP"
# (rotulo da linha, coluna em medidas, fonte do teste, metrica no teste, teste)
MEDS = [("Sharpe ratio", "SR", comp, "SR", "LW-HAC"),
        ("volatility $\\sigma$", "sigma_comp", comp, "var", "DM-HAC"),
        ("Sharpe ratio", "SR", wil, "SR", "Wilcoxon"),
        ("volatility $\\sigma$", "sigma", wil, "sigma", "Wilcoxon"),
        ("turnover TO", "TO", wil, "TO", "Wilcoxon"),
        ("Sectoral Gini index SGI", "SGI", wil, "SGI", "Wilcoxon"),
        ("Gini index GI", "GI", wil, "GI", "Wilcoxon")]


def par(df, metric):
    g = df[(df.metric == metric) & (((df.A == A) & (df.B == B)) | ((df.A == B) & (df.B == A)))]
    fav = np.where(g.A == A, g.favoravel_A, ~g.favoravel_A.astype(bool))
    return g, fav


linhas = ["\\multicolumn{5}{l}{\\emph{Composed series}} \\\\"]
for i, (nome, col, df, metric, teste) in enumerate(MEDS):
    if i == 2:
        linhas.append("\\multicolumn{5}{l}{\\emph{Per portfolio (89 pairs)}} \\\\")
    g, fav = par(df, metric)
    if df is comp:
        efeito = (pv(col)[A] - pv(col)[B]).mean()
    else:
        efeito = np.where(g.A == A, g.hl_diff, -g.hl_diff).mean()
    sig = g.q.values < 0.05
    linhas.append(f"\\quad {nome} & {teste} & {f3(efeito)} & {int((sig & fav).sum())} & {int((sig & ~fav).sum())} \\\\")
open(os.path.join(OUT, "tab2-graph-effect.tex"), "w", encoding="utf-8").write(r"""\begin{table}[htbp]
\centering
\caption{Effect of the sectoral graph, S-OHRP minus OHRP. For each measure: the mean effect over
the 17 windows and the number of windows in which the difference is significant at 5\,\% after
Benjamini--Hochberg, in favour of S-OHRP ($+$) or against it ($-$). Composed series: the mean is the
difference in composed SR and in annualised volatility; the tests are the HAC Sharpe-ratio test of
\citet{ledoit2008} (LW-HAC) and a HAC Diebold--Mariano test on the variance (DM-HAC). Per portfolio:
the mean is the Hodges--Lehmann estimate of the paired difference; the test is the Wilcoxon
signed-rank test over the 89 paired portfolios. Favourable means higher SR and lower $\sigma$, TO,
SGI and GI.}
\label{tab:graph_effect}
\small
\begin{tabular}{llrrr}
\toprule
 & & & \multicolumn{2}{c}{significant windows} \\
\cmidrule(lr){4-5}
Measure & test & mean effect & $+$ & $-$ \\
\midrule
""" + "\n".join(linhas) + r"""
\bottomrule
\end{tabular}
\end{table}
""")

# ---------------------------------------------------------------- Tabela A1
linhas = []
for wl, row in sr.iterrows():
    linhas.append(f"{wl:.1f} & " + " & ".join(negrito(list(row), True)) + " \\\\")
    if wl in (1.0, 2.0):
        linhas.append("\\midrule")
open(os.path.join(OUT, "tabA1-sr-por-wl.tex"), "w", encoding="utf-8").write(r"""\begin{table}[hbp]
\centering
\caption{Composed Sharpe ratio, net of 3\,bps, by window length. Best value per row in bold.}
\label{tab:sr_by_wl}
\footnotesize
\begin{tabular}{l""" + "r" * len(S) + r"""}
\toprule
WL (yr) & """ + " & ".join(ROT[s] for s in S) + r""" \\
\midrule
""" + "\n".join(linhas) + r"""
\bottomrule
\end{tabular}
\end{table}
""")
print("tabelas gravadas em", OUT)
