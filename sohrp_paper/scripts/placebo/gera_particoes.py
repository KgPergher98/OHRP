"""Particoes do controle forte do placebo de setores (D1 = B, 01/11/2026).

  python -I gera_particoes.py <clone OHRP>

Grava em particoes/:
  O1, O2, O3      ortogonais: mesmos tamanhos dos setores reais, informacao mutua com o setor real
                  minimizada (troca gulosa a partir de sementes diferentes)
  D25, D50, D75   dial: 25%, 50% e 75% das acoes com o rotulo embaralhado entre elas, mesmos tamanhos
  <ID>.csv        ticker,label (o label e um nome de setor real, so que na acao errada)
  resumo.csv      informacao mutua de cada particao (P0 = real, P1-P3 = rodada de 30/10 e as novas)

A informacao mutua I(real; falso) e medida em cada data de rebalanceamento sobre as acoes elegiveis
daquela data (o mesmo filtro do simulationFund.py) e tirada a media sobre as 17 janelas x 89 datas.
E essa media que a otimizacao das ortogonais minimiza. Nada aqui usa retorno: so os rotulos e a
lista de acoes elegiveis.
"""
import contextlib
import io
import os
import sys

import numpy
import pandas

CLONE = sys.argv[1]
AQUI = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(AQUI, "particoes")
os.makedirs(OUT, exist_ok=True)
os.chdir(CLONE)
sys.path.insert(0, CLONE)
src = open("simulationFund.py", encoding="utf-8").read()
src = src[: src.index("def calculateData")]
ns = {"__name__": "particoes"}
with contextlib.redirect_stdout(io.StringIO()):
    exec(compile(src, "simulationFund.py", "exec"), ns)
real = ns["sectoralLabels"].label
precos = ns["Xstocks"]
tickers = real.index.tolist()
assert tickers == precos.columns.tolist()
setores = sorted(real.unique())
r_cod = numpy.array([setores.index(s) for s in real])
K = len(setores)

WLS = [0.2, 0.4, 0.6, 0.8, 1.0, 1.2, 1.4, 1.5, 1.6, 1.8, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0]
INITIAL_TIME, HOLDING = 2280, 42


def elegiveis(t, wl):
    """Mesmo filtro do simulationFund.py (linhas 158-176 da tag dissertacao-2026)."""
    n = int(wl * 252)
    xn = precos.iloc[t - n:t, :]
    xn = xn[xn.columns[~pandas.isna(xn.iloc[-1, :])]].pct_change()
    xn[xn == 0] = numpy.nan
    xn = xn.dropna(axis=0, how="all").dropna(axis=1, thresh=int(0.9 * n)).fillna(0)
    v = xn.std(axis=0)
    return v[v > 0].index.tolist()


linhas = []
for wl in WLS:
    t = INITIAL_TIME
    while t < precos.shape[0] - HOLDING:
        e = numpy.zeros(len(tickers), bool)
        e[[tickers.index(c) for c in elegiveis(t, wl)]] = True
        linhas.append(e)
        t += HOLDING
E_todas = numpy.array(linhas)
assert E_todas.shape[0] == 17 * 89, E_todas.shape
# subconjuntos repetidos entram uma vez, com peso
uniq, peso = numpy.unique(E_todas, axis=0, return_counts=True)
E = uniq.astype(float)
peso = peso / peso.sum()
print(f"{E_todas.shape[0]} datas, {len(uniq)} universos distintos, de {int(E.sum(1).min())} a {int(E.sum(1).max())} acoes")
R = numpy.eye(K)[r_cod]


def contagens(f_cod):
    return numpy.einsum("sn,nr,nf->srf", E, R, numpy.eye(K)[f_cod])


def mi_por_data(C):
    n = C.sum((1, 2), keepdims=True)
    p = C / n
    pr = p.sum(2, keepdims=True)
    pf = p.sum(1, keepdims=True)
    with numpy.errstate(divide="ignore", invalid="ignore"):
        termo = numpy.where(p > 0, p * numpy.log2(p / (pr * pf)), 0.0)
    return termo.sum((1, 2))


def mi_media(f_cod):
    return float(mi_por_data(contagens(f_cod)) @ peso)


def ortogonal(seed, iters=60000):
    rng = numpy.random.default_rng(seed)
    f = r_cod.copy()
    rng.shuffle(f)
    C = contagens(f)
    val = float(mi_por_data(C) @ peso)
    for _ in range(iters):
        i, j = rng.integers(len(f), size=2)
        if f[i] == f[j]:
            continue
        ri, rj, fi, fj = r_cod[i], r_cod[j], f[i], f[j]
        C[:, ri, fi] -= E[:, i]; C[:, ri, fj] += E[:, i]
        C[:, rj, fj] -= E[:, j]; C[:, rj, fi] += E[:, j]
        v = float(mi_por_data(C) @ peso)
        if v <= val:
            val = v
            f[i], f[j] = fj, fi
        else:
            C[:, ri, fi] += E[:, i]; C[:, ri, fj] -= E[:, i]
            C[:, rj, fj] += E[:, j]; C[:, rj, fi] -= E[:, j]
    assert abs(val - mi_media(f)) < 1e-9
    return f


def dial(p, seed):
    rng = numpy.random.default_rng(seed)
    f = r_cod.copy()
    idx = rng.choice(len(f), int(round(p * len(f))), replace=False)
    f[idx] = rng.permutation(f[idx])
    return f


def permutacao(seed):
    f = r_cod.copy()
    numpy.random.default_rng(seed).shuffle(f)
    return f


part = {"P0": r_cod.copy()}
for s in (1, 2, 3):
    part[f"P{s}"] = permutacao(s)  # mesma construcao do rodar_placebo.py
for k, s in (("O1", 101), ("O2", 102), ("O3", 103)):
    part[k] = ortogonal(s)
    print(k, f"I medio = {mi_media(part[k]):.3f}", flush=True)
# dial: entre 200 sorteios, fica o de I medio na mediana (escolha so pelos rotulos, para nao depender
# de um sorteio extremo)
for p in (0.25, 0.50, 0.75):
    sorteios = [dial(p, 1000 * int(p * 100) + s) for s in range(200)]
    mis = numpy.array([mi_media(f) for f in sorteios])
    m = int(numpy.argsort(mis)[len(mis) // 2])
    part[f"D{int(p * 100)}"] = sorteios[m]
    print(f"D{int(p * 100)}", f"I medio: mediana {mis[m]:.3f}, faixa {mis.min():.3f}-{mis.max():.3f}", flush=True)

# mesma distribuicao de tamanhos em todas
for k, f in part.items():
    assert (numpy.bincount(f, minlength=K) == numpy.bincount(r_cod, minlength=K)).all(), k

H_real = mi_media(r_cod)
res = []
for k, f in part.items():
    mi = mi_por_data(contagens(f))
    res.append({"particao": k, "I_media": float(mi @ peso), "I_frac_real": float(mi @ peso) / H_real,
                "I_p5": float(numpy.percentile(mi, 5)), "I_p95": float(numpy.percentile(mi, 95)),
                "pct_setor_trocado": float(numpy.mean(f != r_cod)),
                "I_158": float(mi_por_data(numpy.einsum("nr,nf->rf", R, numpy.eye(K)[f])[None])[0])})
    if k not in ("P0", "P1", "P2", "P3"):
        pandas.DataFrame({"ticker": tickers, "label": [setores[c] for c in f]}).to_csv(
            os.path.join(OUT, f"{k}.csv"), index=False)
res = pandas.DataFrame(res)
# as ortogonais tem de ser diferentes entre si
from sklearn.metrics import adjusted_rand_score  # noqa: E402
for a, b in (("O1", "O2"), ("O1", "O3"), ("O2", "O3")):
    print(f"ARI {a} x {b} = {adjusted_rand_score(part[a], part[b]):.3f}")
res.to_csv(os.path.join(OUT, "resumo.csv"), index=False)
pandas.set_option("display.width", 200)
print(res.round(3).to_string(index=False))
