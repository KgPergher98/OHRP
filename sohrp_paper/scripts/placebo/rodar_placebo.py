"""Placebo de setores do S-OHRP: os rotulos de setor que entram no grafo sao embaralhados.

O embaralhamento e uma permutacao fixa dos rotulos entre os 158 tickers (semente `perm`), a mesma
em todas as datas e janelas: o numero de setores e o tamanho de cada um ficam iguais, so a
composicao muda. A permutacao entra SO no L passado ao SOHRP.run; o SGI e as demais medidas
continuam calculados com os setores reais (o sectoralLabels do simulationFund.py nao muda).
perm = 0 nao embaralha: serve para conferir que o executor reproduz a rodada real.

Mesmo desenho do rodar_paper.py (duas fases, cache por worker, 1 thread de BLAS):
  python -I rodar_placebo.py pesos   <particao> <WL> <worker> <n_workers>
  python -I rodar_placebo.py simular <particao> <WL>

<particao> e 0, 1, 2, ... (permutacao com essa semente; resultado em P<n>) ou o nome de um arquivo
de particoes/ gerado pelo gera_particoes.py (O1, D50, ...; resultado em <nome>).
"""
import os
import sys

for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[v] = "1"

import glob  # noqa: E402
import pickle  # noqa: E402

fase, PART, WL = sys.argv[1], sys.argv[2], float(sys.argv[3])
PERM = int(PART) if PART.isdigit() else None
TAG = f"P{PERM}" if PERM is not None else PART
worker, n_workers = (int(sys.argv[4]), int(sys.argv[5])) if fase == "pesos" else (0, 1)
assert fase in ("pesos", "simular")

AQUI = os.path.dirname(os.path.abspath(__file__))
# Layout no repositorio: <clone>/sohrp_paper/scripts/placebo/<este arquivo>; saidas em
# <clone>/sohrp_paper/placebo/{cache,results}/. OHRP_CLONE aponta outro clone, se for preciso.
RAIZ = os.path.abspath(os.path.join(AQUI, "..", ".."))
CLONE = os.path.abspath(os.environ.get("OHRP_CLONE", os.path.join(RAIZ, "..")))
sys.path.insert(0, CLONE)
os.chdir(CLONE)

import numpy  # noqa: E402
import pandas  # noqa: E402

import SOHRP as m_sohrp  # noqa: E402
for m in (m_sohrp, sys.modules["COLPP"]):
    assert os.path.dirname(os.path.abspath(m.__file__)) == CLONE, m.__file__

NOME_EXP = "Placebo"
ESTRATEGIAS = ["SOHRP", "SOHRPvol"]
NOME = {"sharpe": "SOHRP", "volatility": "SOHRPvol"}

CACHE = os.path.join(RAIZ, "placebo", "cache", TAG, f"WL_{WL:.2f}")
OUT = os.path.join(RAIZ, "placebo", "results", TAG)
os.makedirs(CACHE, exist_ok=True)
os.makedirs(OUT, exist_ok=True)

INITIAL_TIME, HOLDING = 2280, 42
precos = pandas.read_csv("datasets/BR_equity_closing_prices.csv", index_col=0, parse_dates=True)
precos = precos.drop(columns=["IBOV", "SELIC"]).dropna(how="all", axis=0)


def n_rebal(ref_date):
    pos = precos.index.get_loc(ref_date) + 1
    n, resto = divmod(pos - INITIAL_TIME, HOLDING)
    assert resto == 0, (ref_date, pos)
    return n


def carrega(pasta):
    d = {}
    for f in sorted(glob.glob(os.path.join(pasta, "worker_*.pkl"))):
        d.update(pickle.load(open(f, "rb")))
    return d


cache_file = os.path.join(CACHE, f"worker_{worker:02d}.pkl")
cache = {}
if fase == "pesos" and os.path.exists(cache_file):
    cache = pickle.load(open(cache_file, "rb"))
if fase == "simular":
    cache = carrega(CACHE)
print(f"{TAG} WL {WL:.2f}: cache com {len(cache)} entradas", flush=True)

FALSO = {}  # ticker -> rotulo embaralhado; preenchido depois do exec, a partir do sectoralLabels real

original = m_sohrp.SOHRP.run


def run(self, X, L, *args, **kwargs):
    metric = kwargs.get("optimize_metric", "volatility")
    ref = X.index[-1]
    chave = (metric, str(ref))
    res = cache.get(chave)
    if res is not None:
        self._bestHyperparams = dict(res["hp"])
        return res["w"].copy()
    if fase == "simular":
        raise KeyError(f"sem pesos para {chave}")
    if n_rebal(ref) % n_workers != worker:
        return pandas.Series(1.0 / X.shape[1], index=X.columns, name="weights")
    L = L.copy()
    L["label"] = [FALSO[t] for t in L.index]
    w = original(self, X, L, *args, **kwargs)
    cache[chave] = {"w": w.copy(), "hp": dict(self._bestHyperparams)}
    pickle.dump(cache, open(cache_file + ".tmp", "wb"))
    os.replace(cache_file + ".tmp", cache_file)
    print(f"[{TAG} w{worker}] {NOME[metric]} {ref.date()} hp={self._bestHyperparams}", flush=True)
    return w


m_sohrp.SOHRP.run = run

src = open("simulationFund.py", encoding="utf-8").read()
src = src[: src.index("# Dispatcher")]
assert src.count("results_dir = 'results/'") == 1
if fase == "pesos":
    src = src.replace("results_dir = 'results/'",
                      "results_dir = __import__('tempfile').mkdtemp() + __import__('os').sep")
else:
    src = src.replace("results_dir = 'results/'", f"results_dir = {repr(OUT + os.sep)}")
antigo = '            print(f"An error occurred for WL = {WL}. Error: {str(e)}")\n'
assert src.count(antigo) == 1
src = src.replace(antigo, antigo + "            raise\n")

ns = {"__name__": "simulationFund_placebo"}
exec(compile(src, os.path.join(CLONE, "simulationFund.py"), "exec"), ns)

real = ns["sectoralLabels"].label
if PERM is None:
    arq = pandas.read_csv(os.path.join(AQUI, "particoes", f"{PART}.csv"), index_col="ticker").label
    assert sorted(arq.index) == sorted(real.index), "particao com tickers diferentes"
    FALSO.update(arq.to_dict())
elif PERM == 0:
    FALSO.update(real.to_dict())
else:
    rotulos = real.values.copy()
    numpy.random.default_rng(PERM).shuffle(rotulos)
    FALSO.update(dict(zip(real.index, rotulos)))
assert pandas.Series(FALSO).value_counts().sort_index().equals(real.value_counts().sort_index())
mudou = numpy.mean([FALSO[t] != real[t] for t in real.index])
print(f"{TAG}: {len(FALSO)} tickers, {real.nunique()} setores, {mudou:.1%} com setor trocado", flush=True)

ns["run_experiment"](name=NOME_EXP, strategies=ESTRATEGIAS, window_lengths=[WL])

if fase == "simular":
    for sufixo in ("Ms", "Ts"):
        assert os.path.exists(os.path.join(OUT, f"{NOME_EXP}_{sufixo}_WL_{WL:.2f}.csv"))
    hp = pandas.DataFrame([{"Strategy": NOME[k[0]], "Metric": k[0], "Date": k[1], **v["hp"]}
                           for k, v in cache.items()]).sort_values(["Strategy", "Date"])
    hp.to_csv(os.path.join(OUT, f"{NOME_EXP}_hiperparametros_WL_{WL:.2f}.csv"), index=False)
    print(f"{TAG} WL {WL:.2f} concluido; datas por estrategia: {hp.groupby('Strategy').size().to_dict()}",
          flush=True)
