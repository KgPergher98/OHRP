"""Analise do placebo de setores: o efeito do grafo setorial real contra o de setores embaralhados.

  python analise_placebo.py <results reais> <results do placebo> <clone OHRP> <pasta de saida>

<results do placebo> tem P1/, P2/, ... com Placebo_{Ms,Ts}_WL_*.csv (S-OHRP e S-OHRP_Vol com setores
embaralhados). Para cada objetivo, compara tres estrategias com o mesmo objetivo:
  global (OHRP / OHRPsr), setorial real (SOHRPvol / SOHRP), setorial embaralhado (placebo).
Grava:
  placebo_medidas.csv   medidas compostas e por carteira de cada placebo, no formato do fatorial.py
  placebo_wilcoxon.csv  real x placebo por carteira (Wilcoxon, direcao pelo Hodges-Lehmann, BH)
e imprime o resumo por regime.
"""
import glob
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

RES, PLAC, CLONE, OUT = sys.argv[1:5]
sys.path.insert(0, CLONE)
from Measures import Measures  # noqa: E402

os.makedirs(OUT, exist_ok=True)
WLS = [0.2, 0.4, 0.6, 0.8, 1.0, 1.2, 1.4, 1.5, 1.6, 1.8, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0]
selic = pd.read_csv(os.path.join(CLONE, "datasets", "SELIC_returns.csv"), index_col=0, parse_dates=True)
COMP = {"SR": lambda r, rf: Measures.sharpe_ratio(series=r, risk_free_rate=rf),
        "sigma_comp": lambda r, rf: Measures.standard_deviation(series=r)}
PORT = {"sigma": "Standard Deviation", "TO": "Turnover Ratio", "SGI": "Sectoral Gini Index",
        "GI": "Gini Index", "SR_port": "Sharpe Ratio"}
OBJ = {"variance": ("OHRP", "SOHRPvol"), "Sharpe": ("OHRPsr", "SOHRP")}
REG = {"curto": lambda w: w <= 1.0, "medio": lambda w: (w > 1.0) & (w <= 2.0), "longo": lambda w: w > 2.0}
MAIOR_MELHOR = {"SR": True, "sigma_comp": False, "sigma": False, "TO": False, "SGI": False, "GI": False,
                "SR_port": True}


def medidas(ts, ms, s, rot):
    r = ts[f"Returns with Cost {s}"].dropna()
    row = {k: float(fn(r, ts["SELIC"].loc[r.index])) for k, fn in COMP.items()}
    g = ms[ms.Strategy == s]
    row.update({k: g[c].mean() for k, c in PORT.items()})
    return {"Strategy": rot, **row}


def le(pasta, nome, wl):
    ts = pd.read_csv(os.path.join(pasta, f"{nome}_Ts_WL_{wl:.2f}.csv"), index_col=0, parse_dates=True)
    ts = ts.loc[ts.index.intersection(selic.index)].join(selic)
    ms = pd.read_csv(os.path.join(pasta, f"{nome}_Ms_WL_{wl:.2f}.csv"))
    return ts, ms


perms = sorted(p for p in glob.glob(os.path.join(PLAC, "*")) if os.path.basename(p) != "P0" and glob.glob(os.path.join(p, "*.csv")))
linhas, testes = [], []
for wl in WLS:
    ts_r, ms_r = le(RES, "ExperimentoPaper", wl)
    for s in ("OHRP", "OHRPsr", "SOHRPvol", "SOHRP"):
        linhas.append({"WL": wl, "perm": "real", **medidas(ts_r, ms_r, s, s)})
    for p in perms:
        pid = os.path.basename(p)
        ts_p, ms_p = le(p, "Placebo", wl)
        for s in ("SOHRPvol", "SOHRP"):
            linhas.append({"WL": wl, "perm": pid, **medidas(ts_p, ms_p, s, s)})
            a = ms_r[ms_r.Strategy == s].set_index("EntryDateRef")
            b = ms_p[ms_p.Strategy == s].set_index("EntryDateRef")
            assert len(a) == len(b) == 89 and a.index.equals(b.index), (wl, pid, s)
            for k, c in PORT.items():
                d = (a[c] - b[c]).dropna().values
                p_val = 1.0 if np.allclose(d, 0) else wilcoxon(d).pvalue
                medias = (d[:, None] + d[None, :]) / 2
                hl = float(np.median(medias[np.triu_indices(len(d))]))
                testes.append({"WL": wl, "perm": pid, "Strategy": s, "metric": k, "hl_real_menos_placebo": hl,
                               "p": p_val, "real_melhor": (hl > 0) == MAIOR_MELHOR[k]})
med = pd.DataFrame(linhas)
med.to_csv(os.path.join(OUT, "placebo_medidas.csv"), index=False)
tst = pd.DataFrame(testes)
# Benjamini-Hochberg dentro de cada medida
tst["q"] = np.nan
for k, g in tst.groupby("metric"):
    p = g.p.values
    o = np.argsort(p)
    q = p[o] * len(p) / np.arange(1, len(p) + 1)
    q = np.minimum.accumulate(q[::-1])[::-1]
    qq = np.empty_like(q)
    qq[o] = np.minimum(q, 1)
    tst.loc[g.index, "q"] = qq
tst.to_csv(os.path.join(OUT, "placebo_wilcoxon.csv"), index=False)

pd.set_option("display.width", 250)
print(f"placebos: {[os.path.basename(p) for p in perms]}")
for obj, (glob_, setor) in OBJ.items():
    print(f"\n=== objetivo {obj}: efeito do grafo = setorial - global ({setor} - {glob_})")
    rows = {}
    for m in ["SR", "sigma_comp", "sigma", "TO", "GI", "SGI"]:
        real = med[med.perm == "real"].pivot(index="WL", columns="Strategy", values=m)
        efeito_real = real[setor] - real[glob_]
        pl = med[(med.perm != "real") & (med.Strategy == setor)].pivot(index="WL", columns="perm", values=m)
        efeito_pl = pl.sub(real[glob_], axis=0)
        sinal = 1 if MAIOR_MELHOR[m] else -1
        # janelas em que o setor real e mais favoravel que TODOS os placebos
        melhor_que_todos = (sinal * efeito_real.values[:, None] > sinal * efeito_pl.values).all(axis=1)
        for nome, f in REG.items():
            idx = f(efeito_real.index)
            rows.setdefault(m, {})[nome] = (f"real {efeito_real[idx].mean():+.3f} | placebo "
                                            f"{efeito_pl[idx].values.mean():+.3f} | real>todos "
                                            f"{int(melhor_que_todos[idx].sum())}/{int(idx.sum())}")
    print(pd.DataFrame(rows).T.to_string())
print("\n=== real x placebo por carteira (Wilcoxon, BH): janelas x placebos com o real significativamente")
print("    melhor / pior, por estrategia e medida (max 17 x n_placebos)")
tab = tst.assign(melhor=(tst.q < 0.05) & tst.real_melhor, pior=(tst.q < 0.05) & ~tst.real_melhor)
print(tab.groupby(["Strategy", "metric"])[["melhor", "pior"]].sum().to_string())
