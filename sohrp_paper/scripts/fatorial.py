"""Fatorial grafo x objetivo da rodada de 2026-10-26 (ExperimentoPaper, 17 janelas, 7 estrategias).

                 variancia     Sharpe
  grafo global   OHRP          OHRPsr
  grafo setorial SOHRPvol      SOHRP

Medidas compostas (serie diaria encadeada, com custo de 3 bps) calculadas com as mesmas funcoes
do Measures.py e o mesmo SELIC do analise_experimentos.py do KgPergher98/OHRP; medidas por
carteira (sigma, turnover, SGI, Gini) como media das 89 carteiras, que e a coluna que a
dissertacao cita.

  python fatorial.py <pasta results> <clone KgPergher98/OHRP> <pasta de saida>
"""
import os
import sys

import numpy as np
import pandas as pd

RES, CLONE, OUT = sys.argv[1:4]
sys.path.insert(0, CLONE)
from Measures import Measures  # noqa: E402

os.makedirs(OUT, exist_ok=True)
WLS = [0.2, 0.4, 0.6, 0.8, 1.0, 1.2, 1.4, 1.5, 1.6, 1.8, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0]
STRATS = ["SOHRP", "SOHRPvol", "OHRPsr", "OHRP", "HRP", "RP", "EW"]
selic = pd.read_csv(os.path.join(CLONE, "datasets", "SELIC_returns.csv"), index_col=0, parse_dates=True)

COMP = {
    "SR": lambda r, rf: Measures.sharpe_ratio(series=r, risk_free_rate=rf),
    "SoR": lambda r, rf: Measures.sortino_ratio(series=r, risk_free_rate=rf),
    "mu": lambda r, rf: Measures.mean_return(series=r),
    "sigma_comp": lambda r, rf: Measures.standard_deviation(series=r),
    "DD": lambda r, rf: Measures.drawdown(series=r),
}
PORT = {"sigma": "Standard Deviation", "TO": "Turnover Ratio", "SGI": "Sectoral Gini Index",
        "GI": "Gini Index", "PI": "Pain Index", "DD_port": "Drawdown"}

linhas = []
for wl in WLS:
    ts = pd.read_csv(os.path.join(RES, f"ExperimentoPaper_Ts_WL_{wl:.2f}.csv"), index_col=0, parse_dates=True)
    ts = ts.loc[ts.index.intersection(selic.index)].join(selic)
    ms = pd.read_csv(os.path.join(RES, f"ExperimentoPaper_Ms_WL_{wl:.2f}.csv"))
    for s in STRATS:
        r = ts[f"Returns with Cost {s}"].dropna()
        row = {"WL": wl, "Strategy": s}
        for k, fn in COMP.items():
            row[k] = float(fn(r, ts["SELIC"].loc[r.index]))
        g = ms[ms.Strategy == s]
        for k, c in PORT.items():
            row[k] = g[c].mean()
        linhas.append(row)
tab = pd.DataFrame(linhas)
tab.to_csv(os.path.join(OUT, "medidas_por_estrategia.csv"), index=False)

# Conferencia do calculo contra o summary_master publicado no repositorio (exp 1 e exp 2).
nome = {"SOHRP": "S-OHRP", "SOHRPvol": "S-OHRP (Vol)"}
pior = 0.0
for exp in ("ExperimentoSOHRP", "ExperimentoOHRP"):
    sm = pd.read_csv(os.path.join(CLONE, "paper", "tables", f"summary_master_{exp}.txt"), sep="\t")
    sm = sm[sm.Metric == "Sharpe Ratio"]
    for _, x in sm.iterrows():
        alvo = tab[(np.isclose(tab.WL, x.WL)) & (tab.Strategy.map(lambda s: nome.get(s, s)) == x.Strategy)]
        if len(alvo):
            pior = max(pior, abs(alvo.SR.iloc[0] - x.Composed_Cost))
print(f"conferencia do SR composto contra o summary_master publicado: max|d| = {pior:.1e}")

# Efeitos do fatorial, por janela.
def pv(m):
    return tab.pivot(index="WL", columns="Strategy", values=m)


efeitos = []
for m in ["SR", "SoR", "mu", "sigma", "DD", "TO", "SGI"]:
    p = pv(m)
    e = pd.DataFrame({
        "grafo|var (SOHRPvol-OHRP)": p.SOHRPvol - p.OHRP,
        "grafo|SR (SOHRP-OHRPsr)": p.SOHRP - p.OHRPsr,
        "objetivo|global (OHRPsr-OHRP)": p.OHRPsr - p.OHRP,
        "objetivo|setor (SOHRP-SOHRPvol)": p.SOHRP - p.SOHRPvol,
    })
    e["interacao"] = e["grafo|SR (SOHRP-OHRPsr)"] - e["grafo|var (SOHRPvol-OHRP)"]
    e.insert(0, "metric", m)
    efeitos.append(e.reset_index())
efeitos = pd.concat(efeitos)
efeitos.to_csv(os.path.join(OUT, "efeitos_fatorial.csv"), index=False)

REG = {"curto (0,2-1,0)": lambda w: w <= 1.0, "medio (1,2-2,0)": lambda w: (w > 1.0) & (w <= 2.0),
       "longo (2,5-5,0)": lambda w: w > 2.0, "todas (17)": lambda w: w > 0}
pd.set_option("display.width", 250)
pd.set_option("display.max_columns", 30)

print("\nSharpe composto com custo, por janela")
sr = pv("SR")[STRATS]
lider = sr.idxmax(axis=1)
print(sr.round(3).assign(lider=lider).to_string())
print("\nMedia por regime (SR composto)")
print(pd.DataFrame({k: sr[f(sr.index)].mean() for k, f in REG.items()}).T.round(3).to_string())
print("\nLider por janela:", lider.value_counts().to_dict())

for m in ["SR", "sigma", "TO", "SGI"]:
    e = efeitos[efeitos.metric == m].set_index("WL").drop(columns="metric")
    print(f"\nEfeitos no {m}: media por regime e [janelas com efeito > 0]")
    rows = {}
    for k, f in REG.items():
        sub = e[f(e.index)]
        rows[k] = {c: f"{sub[c].mean():+.3f} [{int((sub[c] > 0).sum())}/{len(sub)}]" for c in e.columns}
    print(pd.DataFrame(rows).T.to_string())

for m in ["sigma", "TO", "SGI"]:
    print(f"\n{m} (media por carteira), media por regime")
    p = pv(m)[STRATS]
    print(pd.DataFrame({k: p[f(p.index)].mean() for k, f in REG.items()}).T.round(3).to_string())
