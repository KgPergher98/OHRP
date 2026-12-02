"""Confere a rodada do paper contra os resultados publicados no clone (tag dissertacao-2026).

  python -I confere.py valida   valida_exp1 e valida_exp2 contra results/ do clone
  python -I confere.py final    results/ExperimentoPaper_* contra results/ do clone, nas
                                estrategias e janelas que existem nos dois; e a contagem
                                de 89 carteiras por estrategia e janela

Sai com codigo 1 se alguma diferenca passar de 1e-12 ou faltar alguma carteira.
"""
import glob
import os
import sys

import numpy
import pandas

AQUI = os.path.dirname(os.path.abspath(__file__))
# Layout no repositorio KgPergher98/OHRP: <clone>/sohrp_paper/scripts/<este arquivo>.
# Saidas (seed/, cache/, results/, valida_exp*/) ficam em <clone>/sohrp_paper/.
# OHRP_CLONE aponta outro clone, se for preciso.
RAIZ = os.path.dirname(AQUI)
CLONE = os.path.abspath(os.environ.get("OHRP_CLONE", os.path.join(RAIZ, "..")))
REF = os.path.join(CLONE, "results")
TOL = 1e-12
falhas = []


def compara(novo_ms, novo_ts, ref_ms, ref_ts, rotulo):
    a, b = pandas.read_csv(novo_ms), pandas.read_csv(ref_ms)
    comuns = sorted(set(a.Strategy) & set(b.Strategy))
    num = [c for c in b.columns if c in a.columns and pandas.api.types.is_numeric_dtype(b[c])]
    pior_ms = 0.0
    for s in comuns:
        x = a[a.Strategy == s][num].reset_index(drop=True)
        y = b[b.Strategy == s][num].reset_index(drop=True)
        assert x.shape == y.shape, (rotulo, s, x.shape, y.shape)
        pior_ms = max(pior_ms, numpy.nanmax(numpy.abs(x.values - y.values)))
    ta = pandas.read_csv(novo_ts, index_col=0)
    tb = pandas.read_csv(ref_ts, index_col=0)
    cols = [c for c in tb.columns if c in ta.columns]
    assert ta.index.equals(tb.index), rotulo
    pior_ts = numpy.nanmax(numpy.abs(ta[cols].values - tb[cols].values))
    ok = pior_ms <= TOL and pior_ts <= TOL
    if not ok:
        falhas.append(rotulo)
    print(f"{'ok ' if ok else 'FALHA'} {rotulo}: {len(comuns)} estrategias {comuns}, "
          f"max|dMs| = {pior_ms:.1e}, max|dTs| = {pior_ts:.1e}")


def ref_de(wl, sufixo):
    """Arquivos de referencia que existem para a janela (exp 1, exp 2 ou ambos)."""
    return [f for f in (os.path.join(REF, f"Experimento{e}_{sufixo}_WL_{wl}.csv") for e in ("SOHRP", "OHRP"))
            if os.path.exists(f)]


modo = sys.argv[1]
if modo == "valida":
    for pasta in sorted(glob.glob(os.path.join(RAIZ, "valida_exp*"))):
        for ms in sorted(glob.glob(os.path.join(pasta, "*_Ms_WL_*.csv"))):
            nome = os.path.basename(ms)
            compara(ms, ms.replace("_Ms_", "_Ts_"), os.path.join(REF, nome),
                    os.path.join(REF, nome.replace("_Ms_", "_Ts_")), nome)
elif modo == "final":
    for ms in sorted(glob.glob(os.path.join(RAIZ, "results", "ExperimentoPaper_Ms_WL_*.csv"))):
        wl = ms[-8:-4]
        m = pandas.read_csv(ms)
        n = m.groupby("Strategy").size()
        if n.min() != 89 or len(n) != 7:
            falhas.append(f"contagem WL {wl}")
        print(f"WL {wl}: carteiras por estrategia {n.to_dict()}")
        for ref_ms in ref_de(wl, "Ms"):
            compara(ms, ms.replace("_Ms_", "_Ts_"), ref_ms, ref_ms.replace("_Ms_", "_Ts_"),
                    f"WL {wl} x {os.path.basename(ref_ms)}")
else:
    sys.exit("uso: confere.py valida|final")

print("CONFERE_OK" if not falhas else f"CONFERE_FALHOU: {falhas}")
sys.exit(1 if falhas else 0)
