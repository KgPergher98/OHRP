"""Dose-resposta do placebo: o efeito do grafo setorial em funcao da informacao setorial da particao.

  python -I dose_resposta.py <placebo/analise> <scripts/placebo/particoes/resumo.csv>

Le placebo_medidas.csv (do analise_placebo.py). Para cada objetivo e medida:
  efeito(particao, WL) = medida(setorial com a particao) - medida(global com o mesmo objetivo)
  x = fracao da informacao mutua do setor real que a particao guarda (P0/real = 1)
Testes:
  inclinacao: em cada WL, regressao do efeito em x sobre as 10 particoes; Wilcoxon das 17 inclinacoes
  real x ortogonal: em cada WL, efeito(real) - media(O1, O2, O3); Wilcoxon das 17 diferencas
Grava dose_resposta.csv, dose_testes.csv e fig_dose_resposta.png.
"""
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import wilcoxon  # noqa: E402

AN, RESUMO = sys.argv[1:3]
med = pd.read_csv(os.path.join(AN, "placebo_medidas.csv"))
frac = pd.read_csv(RESUMO).set_index("particao").I_frac_real.to_dict()
frac["real"] = frac.pop("P0")
OBJ = {"variância": ("OHRP", "SOHRPvol"), "Sharpe": ("OHRPsr", "SOHRP")}
MED = {"TO": "turnover", "GI": "Gini por ativo", "SGI": "Gini setorial", "sigma_comp": "σ composto",
       "SR": "Sharpe composto"}
MELHOR_MAIOR = {"SR": True}
MEDIO = lambda w: (w > 1.0) & (w <= 2.0)  # noqa: E731

linhas, testes = [], []
for obj, (glob_, setor) in OBJ.items():
    base = med[(med.perm == "real") & (med.Strategy == glob_)].set_index("WL")
    for part, x in frac.items():
        g = med[(med.perm == part) & (med.Strategy == setor)].set_index("WL")
        for m in MED:
            ef = g[m] - base[m]
            linhas.append({"objetivo": obj, "particao": part, "x": x, "medida": m, "media": ef.mean(),
                           "media_medio": ef[MEDIO(ef.index)].mean(), **{f"WL_{w}": v for w, v in ef.items()}})
dr = pd.DataFrame(linhas)
dr.to_csv(os.path.join(AN, "dose_resposta.csv"), index=False)

wcols = [c for c in dr.columns if c.startswith("WL_")]
for (obj, m), g in dr.groupby(["objetivo", "medida"]):
    g = g.set_index("particao")
    x = g.x.values
    incl = np.array([np.polyfit(x.astype(float), g[c].values.astype(float), 1)[0] for c in wcols])
    orto = g.loc[["O1", "O2", "O3"], wcols].astype(float).mean()
    d = (g.loc["real", wcols] - orto).astype(float)
    sinal = 1 if MELHOR_MAIOR.get(m) else -1
    testes.append({"objetivo": obj, "medida": m,
                   "efeito_real": g.loc["real", "media"], "efeito_ortogonal": g.loc[["O1", "O2", "O3"], "media"].mean(),
                   "efeito_P": g.loc[["P1", "P2", "P3"], "media"].mean(),
                   "inclinacao_media": incl.mean(), "p_inclinacao": wilcoxon(incl).pvalue,
                   "real_menos_orto": d.mean(), "janelas_real_melhor": int((sinal * d > 0).sum()),
                   "p_real_orto": wilcoxon(d.values).pvalue})
tt = pd.DataFrame(testes)
tt.to_csv(os.path.join(AN, "dose_testes.csv"), index=False)
pd.set_option("display.width", 250)
print(tt.round(4).to_string(index=False))

# figura: uma coluna por medida, uma cor por objetivo; ponto = particao, barra = faixa entre janelas (p25-p75)
cores = {"variância": "#2a6fb0", "Sharpe": "#c8553d"}
ms = ["TO", "GI", "SGI", "SR"]
fig, axs = plt.subplots(1, len(ms), figsize=(13, 3.4), sharex=True)
for ax, m in zip(axs, ms):
    for obj, c in cores.items():
        g = dr[(dr.objetivo == obj) & (dr.medida == m)].sort_values("x")
        y = g.media_medio if m == "SR" else g.media
        q = g[wcols].quantile([0.25, 0.75], axis=1).T if m != "SR" else None
        if q is not None:
            ax.vlines(g.x, q[0.25], q[0.75], color=c, alpha=0.25, lw=2)
        ax.plot(g.x, y, "-", color=c, lw=1, alpha=0.5)
        ax.plot(g.x, y, "o", color=c, ms=5, label=f"objetivo {obj}")
        r = g[g.particao == "real"]
        ax.plot(r.x, (r.media_medio if m == "SR" else r.media), "o", ms=9, mfc="none", mec=c, mew=1.5)
    ax.axhline(0, color="#888", lw=0.8)
    ax.set_title(MED[m] + (" (regime médio)" if m == "SR" else ""), fontsize=10)
    ax.set_xlabel("informação setorial da partição\n(fração do setor real)", fontsize=8)
    ax.grid(alpha=0.2)
    ax.tick_params(labelsize=8)
axs[0].set_ylabel("efeito do grafo\n(setorial − global)", fontsize=9)
axs[0].legend(fontsize=8, frameon=False)
fig.tight_layout()
fig.savefig(os.path.join(AN, "fig_dose_resposta.png"), dpi=160)
print("figura gravada")
