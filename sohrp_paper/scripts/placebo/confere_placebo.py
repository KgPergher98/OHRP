"""Conferencias do placebo.

  python -I confere_placebo.py identidade <pasta da rodada real>   P0 tem de reproduzir os pesos reais
  python -I confere_placebo.py final <particao> ...               89 carteiras por estrategia e janela
                                                                  (P1 P2 P3 O1 ...; sem nomes, todas com resultado)
"""
import glob
import os
import pickle
import sys

import numpy
import pandas

AQUI = os.path.dirname(os.path.abspath(__file__))
PLAC = os.path.abspath(os.path.join(AQUI, "..", "..", "placebo"))  # <clone>/sohrp_paper/placebo
WINDOWS = [0.2, 0.4, 0.6, 0.8, 1.0, 1.2, 1.4, 1.5, 1.6, 1.8, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0]


def carrega(pasta):
    d = {}
    for f in sorted(glob.glob(os.path.join(pasta, "worker_*.pkl"))):
        d.update(pickle.load(open(f, "rb")))
    return d


modo = sys.argv[1]
if modo == "identidade":
    real_dir = sys.argv[2]
    p0 = carrega(os.path.join(PLAC, "cache", "P0", "WL_1.00"))
    real = {**carrega(os.path.join(real_dir, "seed", "WL_1.00")), **carrega(os.path.join(real_dir, "cache", "WL_1.00"))}
    assert p0, "P0 sem pesos"
    pior = 0.0
    for (metric, data), v in p0.items():
        r = real[("SOHRP", metric, data)]
        d = float(numpy.max(numpy.abs(v["w"].sort_index().values - r["w"].sort_index().values)))
        pior = max(pior, d)
        print(f"{metric} {data}: hp placebo P0 {v['hp']}  real {r['hp']}  max|dw| = {d:.1e}")
        assert v["hp"] == r["hp"]
    assert pior == 0.0, pior
    print("IDENTIDADE_OK")
elif modo == "final":
    falhas = 0
    nomes = sys.argv[2:] or sorted(os.path.basename(p) for p in glob.glob(os.path.join(PLAC, "results", "*"))
                                   if glob.glob(os.path.join(p, "*.csv")))
    for p in (os.path.join(PLAC, "results", n) for n in nomes):
        for wl in WINDOWS:
            f = os.path.join(p, f"Placebo_Ms_WL_{wl:.2f}.csv")
            if not os.path.exists(f):
                print("FALTA", f)
                falhas += 1
                continue
            n = pandas.read_csv(f).groupby("Strategy").size().to_dict()
            ok = n == {"SOHRP": 89, "SOHRPvol": 89}
            falhas += not ok
            print(("ok  " if ok else "ERRO"), os.path.basename(p), wl, n)
    print("FINAL_OK" if falhas == 0 else f"FINAL_COM_{falhas}_FALHAS")
