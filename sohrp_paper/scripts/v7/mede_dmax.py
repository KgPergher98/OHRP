"""d_max do PCA em cada data de rebalanceamento, com o mesmo preparo do simulationFund.py.

  python mede_dmax.py <clone OHRP> <pasta results da rodada> <saida.csv>

Reproduz o preparo de Xn (simulationFund.py:160-190), transpoe como OHRP.run, centra como
OrthoRedDim e chama as funcoes do proprio clone (COLPP.SVD e COLPP.cut_on_ratio) para cada r da
grade. Depois cruza com o (k, d, r) escolhido gravado em ExperimentoPaper_hiperparametros_WL_*.csv.
"""
import os
import sys

import numpy as np
import pandas as pd

CLONE, RES, OUT = sys.argv[1:4]
sys.path.insert(0, CLONE)
os.chdir(CLONE)
from COLPP import COLPP  # noqa: E402

WLS = [0.2, 0.4, 0.6, 0.8, 1.0, 1.2, 1.4, 1.5, 1.6, 1.8, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0]
RS = [0.92, 0.94, 0.96, 0.98, 1.00]
DS = [5, 10, 15, 20, 25, 30, 35]
X = pd.read_csv("datasets/BR_equity_closing_prices.csv", index_col=0, parse_dates=True)
X = X.drop(columns=["IBOV", "SELIC"]).dropna(how="all", axis=0)
T0, HOLD = 2280, 42

linhas = []
for wl in WLS:
    win = int(wl * 252)
    t = T0
    while t < X.shape[0] - HOLD:
        Xn = X.iloc[t - win:t, :].copy()
        ativos = Xn.columns[~pd.isna(Xn.iloc[-1, :])]
        Xn = Xn[ativos].pct_change()
        Xn[Xn == 0] = np.nan
        Xn = Xn.dropna(axis=0, how="all").dropna(axis=1, thresh=int(0.9 * win)).fillna(0)
        vol = Xn.std(axis=0)
        Xn = Xn[vol[vol > 0].index].iloc[1:, :]
        data = Xn.index[-1]
        Z = Xn.transpose()
        Z = Z - Z.mean(axis=0)
        U, S, V = COLPP.SVD(X=Z)
        for r in RS:
            u, s, v = COLPP.cut_on_ratio(U=U, S=S, V=V, pca_ratio=r)
            linhas.append({"WL": wl, "Date": data, "N": Z.shape[0], "T": Z.shape[1], "r": r, "dmax": u.shape[1]})
        t += HOLD
dm = pd.DataFrame(linhas)
dm.to_csv(OUT, index=False)

pd.set_option("display.width", 200)
print("d_max por r (todas as datas e janelas): min / mediana / max")
print(dm.groupby("r").dmax.describe()[["min", "50%", "max"]].to_string())
print("\nfracao dos candidatos (d, r) com d > d_max, por janela")
dm["trunc"] = dm.dmax.apply(lambda m: np.mean([d > m for d in DS]))
print(dm.groupby("WL").agg(dmax_min=("dmax", "min"), dmax_med=("dmax", "median"), trunc=("trunc", "mean")).round(3).to_string())

# cruza com a escolha gravada
esc = []
for wl in WLS:
    h = pd.read_csv(os.path.join(RES, f"ExperimentoPaper_hiperparametros_WL_{wl:.2f}.csv"), parse_dates=["Date"])
    h = h[h.Strategy.isin(["OHRP", "SOHRPvol"])]
    h["WL"] = wl
    esc.append(h)
esc = pd.concat(esc).merge(dm[["WL", "Date", "r", "dmax"]], on=["WL", "Date", "r"], how="left")
print("\nescolhas sem d_max casado:", int(esc.dmax.isna().sum()), "de", len(esc))
esc["truncado"] = esc.d > esc.dmax
print("\nescolhas com d > d_max (dimensao efetiva = d_max < d gravado), por estrategia")
print(esc.groupby("Strategy").truncado.agg(["sum", "count", "mean"]).round(3).to_string())
print("\npor janela (fracao truncada)")
print(esc.pivot_table(index="WL", columns="Strategy", values="truncado", aggfunc="mean").round(2).to_string())
esc["d_efetivo"] = np.minimum(esc.d, esc.dmax)
print("\nd efetivo mais frequente por janela (OHRP / S-OHRP)")
print(esc.groupby(["WL", "Strategy"]).d_efetivo.agg(lambda s: s.mode().iloc[0]).unstack().to_string())
