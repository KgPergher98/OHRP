"""T1 (equivalencia do retorno aritmetico medio), TE entre particoes e T3 (limite teorico) do plano enxuto
revisado. Complementa o testes_formais.py da v14: mesmos arquivos de entrada, mesmo bootstrap.

Duas etapas, nesta ordem:

  1) modo "cego": usa SO as particoes falsas P1-P3 e O1-O3 (nao le pi_EX). Mede o tracking error (TE) e o
     erro-padrao bootstrap de contrastes placebo com a mesma forma dos contrastes de H2 e propoe a margem
     delta. Grava delta_registro.json, que deve ser versionado (commit datado) ANTES da etapa 2.

       python -X utf8 testes_retorno.py cego  <results> <placebo/results> <clone OHRP> <saida>

  2) modo "teste": le delta_registro.json e roda T1 (TOST da diferenca de retorno aritmetico medio) e T3
     (|Delta| contra TE x SR_max) para EX-P, EX-O (H2), P-OHRP, O-OHRP (H1) e EX-OHRP (referencia).
     Opcionalmente aplica Holm global sobre T1 + T5 (o testes_formais_agregado.csv da v14).

       python -X utf8 testes_retorno.py teste <results> <placebo/results> <clone OHRP> <saida> [agregado_T5.csv]

  Sensibilidade ao bloco do bootstrap: BLOCO=2 ou BLOCO=8 (variavel de ambiente), como no testes_formais.py.

Metrica: r_t = "Returns with Cost <estrategia>" (retorno aritmetico diario liquido de custos, nas datas da SELIC,
como na Tabela 4). Para um contraste d_t = sum_S c_S r_{S,t} (sum c_S = 0), Delta = 252 * media(d_t), em %
a.a. TE = sqrt(252) * dp(d_t). As datas sao alinhadas entre todas as estrategias de cada janela.

Conjuntos de janelas: "todas" (17 janelas, a analise principal desde 18/12/2026, comparavel com a Tabela 5)
e "primarias" (0,6, 1,6 e 3,5 anos, uma por regime, agora robustez). Ver CONJ_DELTA. A estatistica de um
conjunto e a media das janelas.

Bootstrap: circular em blocos de BLOCO periodos de manutencao, com os MESMOS indices de periodo em todas as
janelas e estrategias (os 89 periodos tem as mesmas datas), B = 10.000.
"""
import datetime
import json
import os
import sys

import numpy as np
import pandas as pd

MODO = sys.argv[1]
assert MODO in ("cego", "teste"), "modo deve ser 'cego' ou 'teste'"
RES, PLAC, CLONE, OUT = sys.argv[2:6]
T5 = sys.argv[6] if len(sys.argv) > 6 else None
os.makedirs(OUT, exist_ok=True)

WLS = [0.2, 0.4, 0.6, 0.8, 1.0, 1.2, 1.4, 1.5, 1.6, 1.8, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0]
CONJ = {"primarias": [0.6, 1.6, 3.5], "todas": WLS}
# Conjunto que fixa delta e que e a analise principal. Decidido em 18/12/2026, antes de qualquer contraste
# com pi_EX: a media das 17 janelas reduz o SE bootstrap de ~0,95 (uma janela) para 0,23-0,51, entao as
# janelas nao sao redundantes, e as 17 sao comparaveis com a Tabela 5. As "primarias" ficam como robustez.
CONJ_DELTA = "todas"
FAM = {"P": ["P1", "P2", "P3"], "O": ["O1", "O2", "O3"]}
NP = 89
A = 252
B, SEED = 10_000, 20261215
BLOCO = int(os.environ.get("BLOCO", 4))
SUF = "" if BLOCO == 4 else f"_bloco{BLOCO}"
SR_MAX = [0.3, 0.5, 0.8]
Z_PODER = 1.6449 + 1.2816  # z_0,95 + z_0,90: TOST a 5 % com poder de 80 % quando Delta = 0
PASSO = 0.05  # p.p. a.a.: delta e arredondado para cima neste passo
REGISTRO = os.path.join(OUT, "delta_registro.json")

selic = pd.read_csv(os.path.join(CLONE, "datasets", "SELIC_returns.csv"), index_col=0, parse_dates=True)["SELIC"]


def le(pasta, nome, wl, s):
    """Serie diaria de retornos com custo e datas de entrada das 89 carteiras."""
    ms = pd.read_csv(os.path.join(pasta, f"{nome}_Ms_WL_{wl:.2f}.csv"))
    ms = ms[ms.Strategy == s].reset_index(drop=True)
    assert len(ms) == NP, (pasta, wl, s)
    ts = pd.read_csv(os.path.join(pasta, f"{nome}_Ts_WL_{wl:.2f}.csv"), index_col=0, parse_dates=True)
    ts = ts.loc[ts.index.intersection(selic.index)]
    return ts[f"Returns with Cost {s}"].dropna(), pd.to_datetime(ms.EntryDateRef).values


# ---- leitura. No modo cego pi_EX e o OHRP nao sao lidos.
ESTR = FAM["P"] + FAM["O"] + (["OHRP", "EX"] if MODO == "teste" else [])
R, PER = [], []  # por janela: DataFrame dias x estrategias e indice do periodo de cada dia
datas_ref = None
for wl in WLS:
    fontes = {p: (os.path.join(PLAC, p), "Placebo", "SOHRPvol") for p in FAM["P"] + FAM["O"]}
    if MODO == "teste":
        fontes.update({"OHRP": (RES, "ExperimentoPaper", "OHRP"), "EX": (RES, "ExperimentoPaper", "SOHRPvol")})
    series = {}
    for S in ESTR:
        pasta, nome, s = fontes[S]
        r, ent = le(pasta, nome, wl, s)
        datas_ref = ent if datas_ref is None else datas_ref
        assert np.array_equal(ent, datas_ref), ("datas de entrada diferentes", wl, S)
        series[S] = r
    df = pd.concat(series, axis=1, join="inner")
    per = np.searchsorted(datas_ref, df.index.values, side="right") - 1
    assert per.min() == 0 and per.max() == NP - 1, ("periodos incompletos", wl)
    R.append(df)
    PER.append(per)
ANOS = np.mean([len(df) for df in R]) / A
print(f"modo {MODO}: {len(ESTR)} estrategias x {len(WLS)} janelas x {NP} periodos, "
      f"{ANOS:.1f} anos por janela, bloco {BLOCO}")

# ---- pesos de bootstrap (circular, blocos de BLOCO periodos); linha 0 = amostra original
rng = np.random.default_rng(SEED)
nb = int(np.ceil(NP / BLOCO))
ini = rng.integers(0, NP, size=(B, nb))
idx = ((ini[:, :, None] + np.arange(BLOCO)) % NP).reshape(B, -1)[:, :NP]
C = np.zeros((B, NP))
np.add.at(C, (np.repeat(np.arange(B), NP), idx.ravel()), 1)
C = np.vstack([np.ones(NP), C])


def contraste(coef):
    """Para d_t = sum c_S r_S,t: Delta (% a.a.) por janela em cada reamostra, (B+1) x 17, e TE por janela."""
    soma, n, te = np.zeros((len(WLS), NP)), np.zeros((len(WLS), NP)), np.zeros(len(WLS))
    for w, (df, per) in enumerate(zip(R, PER)):
        d = sum(c * df[S].values for S, c in coef.items())
        np.add.at(soma[w], per, d)
        np.add.at(n[w], per, 1)
        te[w] = 100 * np.sqrt(A) * d.std(ddof=1)
    return 100 * A * (C @ soma.T) / (C @ n.T), te


def media(grupo):
    return {S: 1 / len(FAM[grupo]) for S in FAM[grupo]} if grupo in FAM else {grupo: 1.0}


def menos(a, b):
    coef = dict(a)
    for S, c in b.items():
        coef[S] = coef.get(S, 0.0) - c
    return coef


def resume(d, te, conj):
    """Estatistica de um conjunto de janelas: media das janelas."""
    sel = [WLS.index(w) for w in CONJ[conj]]
    tot = d[:, sel].mean(axis=1)
    return tot[0], tot[1:], te[sel].mean()


# =====================================================================================================
if MODO == "cego":
    # contrastes placebo com a forma dos contrastes de H2 (EX - P e EX - O), sem pi_EX:
    #   Pj - media(P sem j): analogo de EX - P (media de 2 em vez de 3, um pouco conservador)
    #   Pj - media(O), Oj - media(P): analogos de EX - O e EX - P com a mesma forma (media de 3)
    #   Oj - media(O sem j): analogo de EX - O
    CONTR = {}
    for F, G in [("P", "O"), ("O", "P")]:
        for j in FAM[F]:
            resto = [k for k in FAM[F] if k != j]
            CONTR[f"{j}-{F}sem{j}"] = menos({j: 1.0}, {k: 1 / len(resto) for k in resto})
            CONTR[f"{j}-{G}"] = menos({j: 1.0}, media(G))
    linhas = []
    for nome, coef in CONTR.items():
        d, te = contraste(coef)
        for conj in CONJ:
            t0, tb, tem = resume(d, te, conj)
            se = tb.std(ddof=1)
            linhas.append({"contraste": nome, "conjunto": conj, "delta_placebo": t0, "TE": tem,
                           "SE_boot": se, "SE_teorico": tem / np.sqrt(ANOS),
                           "delta_min_boot": Z_PODER * se, "delta_min_teorico": Z_PODER * tem / np.sqrt(ANOS)})
    tp = pd.DataFrame(linhas)
    tp.to_csv(os.path.join(OUT, f"te_placebo{SUF}.csv"), index=False)
    pd.set_option("display.width", 250)
    pd.set_option("display.float_format", lambda v: f"{v:.3f}")
    print("\n=== contrastes placebo (% a.a.): TE, erro-padrao bootstrap e margem minima para poder de 80 %")
    print(tp.to_string(index=False))

    prim = tp[tp.conjunto == CONJ_DELTA]
    bruto = prim.delta_min_boot.max()
    delta = float(np.ceil(bruto / PASSO) * PASSO)
    print(f"\nmaior margem minima ({CONJ_DELTA}, bootstrap): {bruto:.3f} p.p. a.a.")
    print(f"delta proposto (arredondado para cima a {PASSO} p.p.): {delta:.2f} p.p. a.a.")
    print("Confira se e economicamente aceitavel (secao 'Poder e Escolha da Margem' do plano). Se for grande")
    print("demais, NAO o reduza: registre e reporte o efeito minimo detectavel.")
    if BLOCO == 4:
        if os.path.exists(REGISTRO):
            sys.exit(f"{REGISTRO} ja existe e nao foi sobrescrito: delta registrado nao se refaz.")
        reg = {"delta_pp_aa": delta, "delta_min_boot_max": bruto, "criterio":
               f"max sobre os contrastes placebo (conjunto {CONJ_DELTA}) de (z_0,95 + z_0,90) x SE bootstrap, "
               f"arredondado para cima a {PASSO} p.p.", "bloco": BLOCO, "B": B, "semente": SEED,
               "conjunto_delta": CONJ_DELTA, "janelas_delta": CONJ[CONJ_DELTA], "anos_por_janela": round(ANOS, 2),
               "gerado_em": datetime.datetime.now().isoformat(timespec="seconds"),
               "contrastes": prim[["contraste", "TE", "SE_boot", "delta_min_boot"]].round(4).to_dict("records")}
        with open(REGISTRO, "w", encoding="utf-8") as f:
            json.dump(reg, f, ensure_ascii=False, indent=2)
        print(f"\ngravado {REGISTRO}. Versione-o (commit datado) ANTES de rodar o modo 'teste'.")
    sys.exit(0)

# =====================================================================================================
# modo teste
if "DELTA_MU_PP" in os.environ:
    DELTA, ORIGEM = float(os.environ["DELTA_MU_PP"]), "variavel DELTA_MU_PP (nao registrada pelo modo cego)"
else:
    assert os.path.exists(REGISTRO), f"rode antes o modo 'cego' (falta {REGISTRO})"
    with open(REGISTRO, encoding="utf-8") as f:
        DELTA, ORIGEM = json.load(f)["delta_pp_aa"], "delta_registro.json"
print(f"delta = {DELTA:.2f} p.p. a.a. ({ORIGEM})")

COMPARA = {"EX-P": ("EX", "P", "H2"), "EX-O": ("EX", "O", "H2"), "P-OHRP": ("P", "OHRP", "H1"),
           "O-OHRP": ("O", "OHRP", "H1"), "EX-OHRP": ("EX", "OHRP", "referencia")}
agreg, janelas, limite = [], [], []
for nome, (a, b, hip) in COMPARA.items():
    d, te = contraste(menos(media(a), media(b)))
    for conj in CONJ:
        t0, tb, tem = resume(d, te, conj)
        lo95, hi95 = np.percentile(tb, [2.5, 97.5])
        lo90, hi90 = np.percentile(tb, [5, 95])
        sel = [WLS.index(w) for w in CONJ[conj]]
        agreg.append({"comparacao": nome, "hipotese": hip, "conjunto": conj, "estimativa": t0,
                      "ic95_lo": lo95, "ic95_hi": hi95, "ic90_lo": lo90, "ic90_hi": hi90,
                      "SE_boot": tb.std(ddof=1), "TE": tem,
                      "p_boot": min(1.0, 2 * min((tb <= 0).mean(), (tb >= 0).mean())),
                      "p_tost": max((tb <= -DELTA).mean(), (tb >= DELTA).mean()), "delta": DELTA,
                      "diferente": (lo95 > 0) or (hi95 < 0), "equivalente": (lo90 > -DELTA) and (hi90 < DELTA),
                      "margem_minima_demonstravel": max(abs(lo90), abs(hi90)),
                      "janelas_positivas": int((d[0, sel] > 0).sum()), "janelas": len(sel)})
        for sr in SR_MAX:  # T3
            lim = tem * sr
            limite.append({"comparacao": nome, "conjunto": conj, "TE": tem, "SR_max": sr, "limite": lim,
                           "abs_estimativa": abs(t0), "abaixo_do_limite": abs(t0) <= lim,
                           "abaixo_do_limite_mais_2SE": abs(t0) <= lim + 1.96 * tb.std(ddof=1)})
    for i, wl in enumerate(WLS):  # descritivo por janela
        l90, h90 = np.percentile(d[1:, i], [5, 95])
        janelas.append({"comparacao": nome, "WL": wl, "estimativa": d[0, i], "TE": te[i],
                        "ic90_lo": l90, "ic90_hi": h90, "equivalente": (l90 > -DELTA) and (h90 < DELTA)})

ag = pd.DataFrame(agreg)


def holm(p):
    p = np.asarray(p, float)
    o = np.argsort(p)
    ps = np.minimum(np.maximum.accumulate(p[o] * (len(p) - np.arange(len(p)))), 1)
    adj = np.empty_like(ps)
    adj[o] = ps
    return adj


# Holm sobre T1 dentro de cada conjunto: diferenca (4 comparacoes de H1 e H2) e equivalencia (2 de H2)
ag["p_holm_T1"], ag["p_tost_holm"] = np.nan, np.nan
for conj, g in ag[ag.hipotese != "referencia"].groupby("conjunto"):
    ag.loc[g.index, "p_holm_T1"] = holm(g.p_boot)
    h2 = g[g.hipotese == "H2"]
    ag.loc[h2.index, "p_tost_holm"] = holm(h2.p_tost)

saidas = {"retorno_T1_agregado": ag, "retorno_T1_por_janela": pd.DataFrame(janelas),
          "retorno_T3_limite": pd.DataFrame(limite)}

# Holm global do plano: T1 (17 janelas, comparavel com a v14) + T5 (testes_formais_agregado.csv)
if T5:
    t5 = pd.read_csv(T5)
    t5 = t5[t5.comparacao.isin(["EX-P", "EX-O", "P-OHRP", "O-OHRP"])][["comparacao", "medida", "p_boot"]]
    t1 = ag[(ag.conjunto == "todas") & (ag.hipotese != "referencia")][["comparacao", "p_boot"]].assign(medida="mu")
    hg = pd.concat([t1, t5], ignore_index=True)
    hg["p_holm_global"] = holm(hg.p_boot)
    saidas["holm_global_T1_T5"] = hg

for nome, df in saidas.items():
    df.to_csv(os.path.join(OUT, f"{nome}{SUF}.csv"), index=False)

pd.set_option("display.width", 250)
pd.set_option("display.float_format", lambda v: f"{v:.3f}")
print("\n=== T1: diferenca de retorno aritmetico medio (% a.a.), IC bootstrap, TOST contra +-delta")
print(ag[["comparacao", "conjunto", "estimativa", "ic90_lo", "ic90_hi", "TE", "p_holm_T1", "p_tost_holm",
          "equivalente", "margem_minima_demonstravel", "janelas_positivas", "janelas"]].to_string(index=False))
print("\n=== T3: |Delta| contra TE x SR_max")
print(pd.DataFrame(limite).to_string(index=False))
if T5:
    print("\n=== Holm global (T1 nas 17 janelas + T5)")
    print(saidas["holm_global_T1_T5"].to_string(index=False))
