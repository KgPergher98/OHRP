"""Numeros citados na prosa da v7 (so as 5 estrategias de variancia).

  python numeros_v7.py <pasta analise-v7> <pasta results>
"""
import os, sys
import numpy as np, pandas as pd
ANA, RES = sys.argv[1:3]
S = ["SOHRPvol", "OHRP", "HRP", "RP", "EW"]
med = pd.read_csv(os.path.join(ANA, "medidas_por_estrategia.csv"))
med = med[med.Strategy.isin(S)]
comp = pd.read_csv(os.path.join(ANA, "testes_serie_composta.csv"))
wil = pd.read_csv(os.path.join(ANA, "wilcoxon_por_carteira.csv"))
cor = pd.read_csv(os.path.join(ANA, "correlacoes.csv"))
pv = lambda m: med.pivot(index="WL", columns="Strategy", values=m)[S]
pd.set_option("display.width", 250)
sr = pv("SR")
print("SR medio 17 janelas:\n", sr.mean().round(3).to_string())
print("dp SR entre janelas:\n", sr.std().round(3).to_string())
print("S-OHRP > HRP em", int((sr.SOHRPvol > sr.HRP).sum()), "; OHRP > HRP em", int((sr.OHRP > sr.HRP).sum()))
print("S-OHRP > OHRP em", int((sr.SOHRPvol > sr.OHRP).sum()), "; mean diff", round((sr.SOHRPvol - sr.OHRP).mean(), 3))
for s in ["SOHRPvol", "OHRP"]:
    print(s, "min", sr[s].min().round(3), sr[s].idxmin(), "max", sr[s].max().round(3), sr[s].idxmax())
print("HRP acima de RP e EW em todas?", bool(((sr.HRP > sr.RP) & (sr.HRP > sr.EW)).all()))
print("max SR por janela:", sr.idxmax(axis=1).value_counts().to_dict())
for m in ["sigma_comp", "sigma"]:
    p = pv(m); print(m, "min por janela:", p.idxmin(axis=1).value_counts().to_dict())
dd = pv("DD"); print("DD melhor (maior) por janela:", dd.idxmax(axis=1).value_counts().to_dict())
for m in ["sigma_comp", "DD", "TO", "SGI", "GI", "PI"]:
    print(m, pv(m).mean().round(3).to_dict())
print("regimes SR:")
for nome, f in [("short", lambda w: w <= 1), ("medium", lambda w: (w > 1) & (w <= 2)), ("long", lambda w: w > 2)]:
    print(" ", nome, sr[f(sr.index)].mean().round(3).to_dict())
print("medio: S-OHRP > OHRP em", int((sr.SOHRPvol > sr.OHRP)[(sr.index > 1) & (sr.index <= 2)].sum()), "de 6")
# testes composta
for m in ["SR", "var"]:
    g = comp[comp.metric == m]
    print(f"composta {m}: p<5% {int((g.p < .05).sum())}/{len(g)} (esperado {0.05*len(g):.1f}); q<5% {int((g.q < .05).sum())}; min q {g.q.min():.3f}")
for m in ["SR", "SoR", "mu", "sigma", "TO", "SGI", "GI", "DD", "PI"]:
    g = wil[wil.metric == m]
    print(f"carteira {m}: q<5% {int((g.q < .05).sum())}/{len(g)}")
def par(df, metric, a="SOHRPvol", b="OHRP"):
    g = df[(df.metric == metric) & (((df.A == a) & (df.B == b)) | ((df.A == b) & (df.B == a)))].copy()
    fav = np.where(g.A == a, g.favoravel_A, ~g.favoravel_A.astype(bool))
    sig = g.q.values < .05
    return int((sig & fav).sum()), int((sig & ~fav).sum()), g
print("\nS-OHRP - OHRP, contagens BH (+favoravel/-desfavoravel):")
for df, m in [(comp, "SR"), (comp, "var"), (wil, "SR"), (wil, "sigma"), (wil, "TO"), (wil, "SGI"), (wil, "GI"), (wil, "DD"), (wil, "PI"), (wil, "mu")]:
    a, b, g = par(df, m)
    col = "diff" if df is comp else "hl_diff"
    ef = np.where(g.A == "SOHRPvol", g[col], -g[col]).mean()
    print(f"  {'comp' if df is comp else 'cart'} {m}: +{a} -{b}  efeito medio {ef:.4f}")
print("efeito composto sigma (pp):", round(((pv('sigma_comp').SOHRPvol - pv('sigma_comp').OHRP).mean()) * 100, 2))
print("TO S-OHRP-OHRP por janela min/max:", (pv("TO").SOHRPvol - pv("TO").OHRP).agg(["min", "max"]).round(3).to_dict())
print("GI S-OHRP-OHRP min/max:", (pv("GI").SOHRPvol - pv("GI").OHRP).agg(["min", "max"]).round(3).to_dict(), "neg em", int(((pv('GI').SOHRPvol - pv('GI').OHRP) < 0).sum()))
print("SGI S-OHRP-OHRP:", round((pv("SGI").SOHRPvol - pv("SGI").OHRP).mean(), 4))
# vs HRP
for s in ["SOHRPvol", "OHRP"]:
    a, b, g = par(comp, "SR", s, "HRP"); print(s, "x HRP SR composto BH +", a, "-", b)
    a, b, g = par(comp, "var", s, "HRP"); print(s, "x HRP var composta BH +", a, "-", b)
# correlacoes
M = cor.groupby(["A", "B"]).rho.mean()
print("\ncorrelacoes medias:\n", M.round(3).to_string())
g = cor[(cor.A == "SOHRPvol") & (cor.B == "OHRP")].sort_values("WL")
reg = lambda w: "short" if w <= 1 else ("medium" if w <= 2 else "long")
print("S-OHRP x OHRP por regime:", g.groupby(g.WL.map(reg)).rho.mean().round(3).to_dict(), "min", g.rho.min().round(3), "max", g.rho.max().round(3))
# retornos acumulados
print("\nacumulado fim:")
for wl in [0.6, 1.2, 1.5, 3.0]:
    ts = pd.read_csv(os.path.join(RES, f"ExperimentoPaper_Ts_WL_{wl:.2f}.csv"), index_col=0, parse_dates=True)
    print(" ", wl, {s: round(float((1 + ts[f'Returns with Cost {s}'].fillna(0)).prod()), 1) for s in S})
# estabilidade da selecao
print("\nselecao:")
rows = []
for wl in [0.2, 0.4, 0.6, 0.8, 1.0, 1.2, 1.4, 1.5, 1.6, 1.8, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0]:
    h = pd.read_csv(os.path.join(RES, f"ExperimentoPaper_hiperparametros_WL_{wl:.2f}.csv"))
    for s in h.Strategy.unique():
        g = h[h.Strategy == s].sort_values("Date")
        trip = list(zip(g.d, g.k, g.r))
        muda = np.mean([trip[i] != trip[i - 1] for i in range(1, len(trip))])
        rows.append({"WL": wl, "S": s, "metric": g.Metric.iloc[0], "muda": muda,
                     "kmax": g.k.value_counts(normalize=True).iloc[0], "dmode": g.d.mode().iloc[0],
                     "rmode": g.r.mode().iloc[0], "n": len(g)})
st = pd.DataFrame(rows)
print(st.groupby(["S", "metric"]).agg(muda_min=("muda", "min"), muda_max=("muda", "max"), kmax=("kmax", "max"), n=("n", "max")).round(3))
for s in st.S.unique():
    x = st[st.S == s]
    print(s, "d mode==5 em", int((x.dmode == 5).sum()), "; r mode==0.92 em", int(np.isclose(x.rmode, 0.92).sum()), "; d modes", x.dmode.value_counts().to_dict(), "; r modes", x.rmode.value_counts().to_dict())
