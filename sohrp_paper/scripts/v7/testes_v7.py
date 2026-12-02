"""v7 do paper: os mesmos testes do testes.py, so com as 5 estrategias de variancia
(S-OHRP, OHRP, HRP, RP, EW). A familia do BH passa a 10 pares x 17 janelas = 170 por medida.

Testes e correlacoes da rodada de 2026-10-26 (ExperimentoPaper, 17 janelas).

Duas camadas de teste, para os 21 pares de estrategias em cada janela:

1. Por carteira (89 periodos de 42 dias): Wilcoxon pareado bicaudal em nove medidas, a camada
   que a dissertacao usa. A direcao vem do estimador de Hodges-Lehmann (mediana das medias de
   Walsh das diferencas), o estimador coerente com o teste de postos sinalizados. A analise
   publicada decide pela comparacao das medianas de cada estrategia, que discorda do HL em
   ~10% dos pares; as duas colunas ficam no CSV para comparar.
2. Na serie diaria composta, com custo, robusta a dependencia serial:
   - Sharpe: Ledoit e Wolf (2008), metodo delta com variancia HAC (Newey-West, Bartlett, lag
     floor(4 (T/100)^(2/9))) sobre os retornos em excesso a SELIC;
   - volatilidade: Diebold-Mariano com HAC sobre d_t = (r1 - m1)^2 - (r2 - m2)^2.

Os p-valores recebem Benjamini-Hochberg dentro de cada medida (familia = janelas x pares). Os
testes sao reportados com e sem a correcao.

Correlacoes: Pearson entre as series diarias com custo, por janela.

  python testes.py <pasta results> <clone KgPergher98/OHRP> <pasta de saida>
"""
import itertools
import os
import sys

import numpy as np
import pandas as pd
from scipy import stats

RES, CLONE, OUT = sys.argv[1:4]
os.makedirs(OUT, exist_ok=True)
WLS = [0.2, 0.4, 0.6, 0.8, 1.0, 1.2, 1.4, 1.5, 1.6, 1.8, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0]
STRATS = ["SOHRPvol", "OHRP", "HRP", "RP", "EW"]  # v7: so o objetivo de variancia
PARES = list(itertools.combinations(STRATS, 2))
# medida -> (coluna no Ms, +1 se maior e melhor, -1 se menor e melhor)
MEDIDAS = {"SR": ("Sharpe Ratio", 1), "SoR": ("Sortino Ratio", 1), "mu": ("Mean Return", 1),
           "sigma": ("Standard Deviation", -1), "DD": ("Drawdown", 1), "PI": ("Pain Index", -1),
           "GI": ("Gini Index", -1), "SGI": ("Sectoral Gini Index", -1), "TO": ("Turnover Ratio", -1)}
selic = pd.read_csv(os.path.join(CLONE, "datasets", "SELIC_returns.csv"), index_col=0, parse_dates=True)["SELIC"]


def regime(wl):
    return "curto" if wl <= 1.0 else ("medio" if wl <= 2.0 else "longo")


def bh(p):
    """Benjamini-Hochberg: q-valores na ordem original."""
    p = np.asarray(p, float)
    n = len(p)
    o = np.argsort(p)
    q = p[o] * n / np.arange(1, n + 1)
    q = np.minimum.accumulate(q[::-1])[::-1]
    out = np.empty(n)
    out[o] = np.minimum(q, 1.0)
    return out


def hac_cov(y):
    """Covariancia de longo prazo (Newey-West, Bartlett) das colunas de y, ja centradas."""
    T = y.shape[0]
    L = int(np.floor(4 * (T / 100) ** (2 / 9)))
    S = y.T @ y / T
    for l in range(1, L + 1):
        G = y[l:].T @ y[:-l] / T
        S += (1 - l / (L + 1)) * (G + G.T)
    return S


def lw_sharpe(e1, e2):
    """Ledoit-Wolf (2008), HAC: diferenca de Sharpe diario e p-valor bicaudal."""
    m1, m2 = e1.mean(), e2.mean()
    g1, g2 = (e1 ** 2).mean(), (e2 ** 2).mean()
    v1, v2 = g1 - m1 ** 2, g2 - m2 ** 2
    diff = m1 / np.sqrt(v1) - m2 / np.sqrt(v2)
    y = np.column_stack([e1 - m1, e2 - m2, e1 ** 2 - g1, e2 ** 2 - g2])
    grad = np.array([g1 / v1 ** 1.5, -g2 / v2 ** 1.5, -m1 / (2 * v1 ** 1.5), m2 / (2 * v2 ** 1.5)])
    se = np.sqrt(grad @ hac_cov(y) @ grad / len(e1))
    return diff, 2 * stats.norm.sf(abs(diff / se))


def dm_var(r1, r2):
    """Diebold-Mariano HAC sobre a diferenca dos quadrados centrados: variancia 1 - variancia 2."""
    d = (r1 - r1.mean()) ** 2 - (r2 - r2.mean()) ** 2
    dc = (d - d.mean())[:, None]
    se = np.sqrt(hac_cov(dc)[0, 0] / len(d))
    return d.mean(), 2 * stats.norm.sf(abs(d.mean() / se))


wil, comp, corr = [], [], []
dif_sd = 0.0
for wl in WLS:
    ms = pd.read_csv(os.path.join(RES, f"ExperimentoPaper_Ms_WL_{wl:.2f}.csv"))
    ts = pd.read_csv(os.path.join(RES, f"ExperimentoPaper_Ts_WL_{wl:.2f}.csv"), index_col=0, parse_dates=True)
    ts = ts.loc[ts.index.intersection(selic.index)]
    rf = selic.loc[ts.index].values
    R = {s: ts[f"Returns with Cost {s}"].values for s in STRATS}
    assert all(np.isfinite(v).all() for v in R.values()), wl
    for s in STRATS:
        dif_sd = max(dif_sd, abs(np.std(R[s], ddof=1) / np.std(R[s] - rf, ddof=1) - 1))
    C = pd.DataFrame(R).corr()
    for a, b in PARES:
        corr.append({"WL": wl, "A": a, "B": b, "rho": C.loc[a, b]})
        # por carteira
        for m, (col, sinal) in MEDIDAS.items():
            x = ms[ms.Strategy == a][col].values
            y = ms[ms.Strategy == b][col].values
            ok = np.isfinite(x) & np.isfinite(y)
            d = x[ok] - y[ok]
            p = stats.wilcoxon(x[ok], y[ok]).pvalue if np.any(d != 0) else 1.0
            walsh = (d[:, None] + d[None, :]) / 2
            hl = float(np.median(walsh[np.triu_indices(len(d))]))
            wil.append({"WL": wl, "regime": regime(wl), "metric": m, "A": a, "B": b,
                        "hl_diff": hl, "med_diff": float(np.median(d)),
                        "med_A_menos_med_B": float(np.median(x[ok]) - np.median(y[ok])),
                        "p": p, "favoravel_A": sinal * hl > 0})
        # serie composta
        dsr, p = lw_sharpe(R[a] - rf, R[b] - rf)
        comp.append({"WL": wl, "regime": regime(wl), "metric": "SR", "A": a, "B": b,
                     "diff": dsr * np.sqrt(252), "p": p, "favoravel_A": dsr > 0})
        dv, p = dm_var(R[a], R[b])
        comp.append({"WL": wl, "regime": regime(wl), "metric": "var", "A": a, "B": b,
                     "diff": dv * 252, "p": p, "favoravel_A": dv < 0})

wil, comp, corr = pd.DataFrame(wil), pd.DataFrame(comp), pd.DataFrame(corr)
for df in (wil, comp):
    df["q"] = np.nan
    for m, g in df.groupby("metric"):
        df.loc[g.index, "q"] = bh(g.p.values)
wil.to_csv(os.path.join(OUT, "wilcoxon_por_carteira.csv"), index=False)
comp.to_csv(os.path.join(OUT, "testes_serie_composta.csv"), index=False)
corr.to_csv(os.path.join(OUT, "correlacoes.csv"), index=False)
print(f"max |dp(r)/dp(r - rf) - 1| = {dif_sd:.1e}  (Sharpe do Measures x forma padrao do LW)")
print(f"testes: {len(wil)} Wilcoxon por carteira, {len(comp)} na serie composta")

