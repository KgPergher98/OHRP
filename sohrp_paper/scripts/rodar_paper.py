"""Rodada do paper S-OHRP: 7 estrategias em 17 janelas, com o codigo da tag dissertacao-2026.

Roda o protocolo do simulationFund.py do clone (laco sem mudanca, cortado em "# Dispatcher"),
com uma estrategia a mais: OHRPsr, o OHRP com o (k, d, r) escolhido pelo Sharpe in-sample
(OHRP.run ja aceita optimize_metric="sharpe"). Completa o fatorial grafo x objetivo:

                 variancia     Sharpe
  grafo global   OHRP          OHRPsr
  grafo setorial SOHRPvol      SOHRP

Duas fases, como na rodada da dissertacao (os pesos de uma data nao dependem das anteriores):
  pesos    calcula as estrategias otimizadas nas datas do worker e grava em cache/WL_x/
  simular  roda o laco inteiro lendo os pesos e grava Ms/Ts/hiperparametros

Os pesos ja calculados na rodada final da dissertacao (mesmo codigo, 1 thread) entram como
semente, lida de seed/WL_x/ e nunca alterada.

Uso:
  python -I rodar_paper.py pesos   <exp> <WL> <worker> <n_workers>
  python -I rodar_paper.py simular <exp> <WL>
exp: 1 e 2 = experimentos da dissertacao (so para validar contra results/ do clone);
     3 = ExperimentoPaper (as 7 estrategias).
"""
import os
import sys

for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[v] = "1"

import glob  # noqa: E402
import pickle  # noqa: E402

fase, EXP, WL = sys.argv[1], int(sys.argv[2]), float(sys.argv[3])
worker, n_workers = (int(sys.argv[4]), int(sys.argv[5])) if fase == "pesos" else (0, 1)
assert fase in ("pesos", "simular") and EXP in (1, 2, 3)

AQUI = os.path.dirname(os.path.abspath(__file__))
# Layout no repositorio KgPergher98/OHRP: <clone>/sohrp_paper/scripts/<este arquivo>.
# Saidas (seed/, cache/, results/, valida_exp*/) ficam em <clone>/sohrp_paper/.
# OHRP_CLONE aponta outro clone, se for preciso.
RAIZ = os.path.dirname(AQUI)
CLONE = os.path.abspath(os.environ.get("OHRP_CLONE", os.path.join(RAIZ, "..")))
sys.path.insert(0, CLONE)
os.chdir(CLONE)

import pandas  # noqa: E402

import OHRP as m_ohrp  # noqa: E402
import SOHRP as m_sohrp  # noqa: E402
for m in (m_ohrp, m_sohrp, sys.modules["COLPP"]):
    assert os.path.dirname(os.path.abspath(m.__file__)) == CLONE, m.__file__

WINDOWS = [0.2, 0.4, 0.6, 0.8, 1.0, 1.2, 1.4, 1.5, 1.6, 1.8, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0]
PAPER = {"name": "ExperimentoPaper",
         "strategies": ["SOHRP", "SOHRPvol", "OHRP", "OHRPsr", "HRP", "EW", "RP"]}
# (classe, metrica otimizada) -> nome da estrategia na saida
NOME = {("OHRP", "volatility"): "OHRP", ("OHRP", "sharpe"): "OHRPsr",
        ("SOHRP", "sharpe"): "SOHRP", ("SOHRP", "volatility"): "SOHRPvol"}

SEED = os.path.join(RAIZ, "seed", f"WL_{WL:.2f}")
CACHE = os.path.join(RAIZ, "cache", f"WL_{WL:.2f}")
OUT = os.path.join(RAIZ, "results" if EXP == 3 else f"valida_exp{EXP}")
os.makedirs(CACHE, exist_ok=True)
os.makedirs(OUT, exist_ok=True)

INITIAL_TIME, HOLDING = 2280, 42
precos = pandas.read_csv("datasets/BR_equity_closing_prices.csv", index_col=0, parse_dates=True)
precos = precos.drop(columns=["IBOV", "SELIC"]).dropna(how="all", axis=0)


def n_rebal(ref_date):
    """Numero do rebalanceamento a partir da data de referencia (= Xstocks.index[t-1])."""
    pos = precos.index.get_loc(ref_date) + 1
    n, resto = divmod(pos - INITIAL_TIME, HOLDING)
    assert resto == 0, (ref_date, pos)
    return n


def carrega(pasta):
    d = {}
    for f in sorted(glob.glob(os.path.join(pasta, "worker_*.pkl"))):
        d.update(pickle.load(open(f, "rb")))
    return d


seed = carrega(SEED)
cache_file = os.path.join(CACHE, f"worker_{worker:02d}.pkl")
cache = {}
if fase == "pesos" and os.path.exists(cache_file):
    cache = pickle.load(open(cache_file, "rb"))
if fase == "simular":
    cache = carrega(CACHE)
print(f"WL {WL:.2f}: semente com {len(seed)} entradas, cache com {len(cache)}", flush=True)


def embrulha(cls, nome):
    original = cls.run

    def run(self, X, *args, **kwargs):
        metric = kwargs.get("optimize_metric", "volatility")
        ref = X.index[-1]
        chave = (nome, metric, str(ref))
        res = seed.get(chave) or cache.get(chave)
        if res is not None:
            self._bestHyperparams = dict(res["hp"])
            return res["w"].copy()
        if fase == "simular":
            raise KeyError(f"sem pesos para {chave}")
        if n_rebal(ref) % n_workers != worker:
            return pandas.Series(1.0 / X.shape[1], index=X.columns, name="weights")
        w = original(self, X, *args, **kwargs)
        cache[chave] = {"w": w.copy(), "hp": dict(self._bestHyperparams)}
        pickle.dump(cache, open(cache_file + ".tmp", "wb"))
        os.replace(cache_file + ".tmp", cache_file)
        print(f"[w{worker}] {NOME[(nome, metric)]} {ref.date()} hp={self._bestHyperparams}", flush=True)
        return w

    cls.run = run


embrulha(m_ohrp.OHRP, "OHRP")
embrulha(m_sohrp.SOHRP, "SOHRP")

src = open("simulationFund.py", encoding="utf-8").read()
src = src[: src.index("# Dispatcher")]
assert src.count("results_dir = 'results/'") == 1
if fase == "pesos":
    src = src.replace("results_dir = 'results/'",
                      "results_dir = __import__('tempfile').mkdtemp() + __import__('os').sep")
else:
    src = src.replace("results_dir = 'results/'", f"results_dir = {repr(OUT + os.sep)}")

# OHRPsr: o mesmo OHRP, com o (k, d, r) escolhido pelo Sharpe in-sample.
gancho = "                # Perform HRP\n"
assert src.count(gancho) == 1
bloco = (
    '                if "OHRPsr" in strategies:\n'
    '                    ohrp_sr = OHRP(codep = "pearson", linkage = "ward")\n'
    "                    temporaryData['weights']['OHRPsr'] = ohrp_sr.run(\n"
    "                        X = Xn.copy(),\n"
    "                        k = list_of_k,\n"
    "                        d = list_of_d,\n"
    "                        r = list_of_r,\n"
    '                        optimize_metric = "sharpe"\n'
    "                    )\n\n"
)
src = src.replace(gancho, bloco + gancho)
# O run_experiment engole excecoes por janela; aqui uma falha tem de derrubar o processo.
antigo = '            print(f"An error occurred for WL = {WL}. Error: {str(e)}")\n'
assert src.count(antigo) == 1
src = src.replace(antigo, antigo + "            raise\n")

ns = {"__name__": "simulationFund_paper"}
exec(compile(src, os.path.join(CLONE, "simulationFund.py"), "exec"), ns)

cfg = PAPER if EXP == 3 else ns["EXPERIMENTS"][EXP]
ns["run_experiment"](name=cfg["name"], strategies=cfg["strategies"], window_lengths=[WL])

if fase == "simular":
    for sufixo in ("Ms", "Ts"):
        assert os.path.exists(os.path.join(OUT, f"{cfg['name']}_{sufixo}_WL_{WL:.2f}.csv"))
    todos = {**seed, **cache}
    hp = pandas.DataFrame([{"Strategy": NOME[(k[0], k[1])], "Metric": k[1], "Date": k[2], **v["hp"]}
                           for k, v in todos.items()])
    hp = hp[hp.Strategy.isin(cfg["strategies"])].sort_values(["Strategy", "Date"])
    hp.to_csv(os.path.join(OUT, f"{cfg['name']}_hiperparametros_WL_{WL:.2f}.csv"), index=False)
    n = hp.groupby("Strategy").size().to_dict()
    print(f"{cfg['name']} WL {WL:.2f} concluido em {OUT}; datas por estrategia: {n}", flush=True)
