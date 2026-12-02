# S-OHRP paper: scripts and data

This folder reproduces every table and figure of the paper *Investigating the Sectoral Effect in
Orthogonal Hierarchical Risk Parity: Sector Information or Block Structure?* (Pergher, Soldera and
Scharcanski). It uses the OHRP and S-OHRP implementation at the root of this repository, unchanged.

Code comments are in Portuguese, the language the scripts were written in; the outputs (tables and
figures) are in English.

## What is included

| Path | Content |
|---|---|
| `results/` | the main backtest: `ExperimentoPaper_{Ms,Ts,hiperparametros}_WL_*.csv` for the 17 window lengths (per-portfolio measures, daily composed returns and the selected `(k, d, r)`) |
| `analise-v7/` | the measures and the hypothesis tests computed from `results/` |
| `placebo/analise/` | the measures of the placebo runs and the dose-response of the graph effect |
| `scripts/placebo/particoes/` | the six counterfeit partitions (D25, D50, D75, O1, O2, O3) and their mutual information with the exchange sectors (`resumo.csv`); P1 to P3 are seeded permutations built on the fly |
| `scripts/` | everything that produces the files above and the tables and figures of the paper |

The raw backtests of the nine placebo partitions (about 60 MB) are not included; `placebo/analise/`
holds what the paper uses from them. The main backtest also computes the Sharpe-selected variants
(`SOHRP`, `OHRPsr` in the files); the paper reports only the variance-selected ones (`SOHRPvol` is
S-OHRP and `OHRP` is OHRP) and the benchmarks.

## Reproducing the tables and figures (minutes)

Python 3.11 with the packages of `../requirements.txt`. From the repository root:

```bash
P=sohrp_paper
python $P/scripts/v7/testes_v7.py   $P/results . $P/analise-v7     # tests and correlations
python $P/scripts/v7/tabelas_v7.py  $P/analise-v7 out/tables       # Tables 2, 3 and A1
python $P/scripts/v7/figuras_v7.py  $P/analise-v7 out/images       # Figs. 2, 4, 5 and A1
python $P/scripts/placebo/dose_resposta.py $P/placebo/analise $P/scripts/placebo/particoes/resumo.csv
python $P/scripts/placebo/figuras_tabelas_v5.py $P . out           # Fig. 1 and Table 1 (partitions)
python $P/scripts/v7/placebo_v7.py  $P out                         # Figs. 3 and 6, Table 4
python $P/scripts/v7/numeros_v7.py  $P/analise-v7 $P/results       # numbers quoted in the text
```

`figuras_tabelas_v5.py` also writes older versions of Figs. 3 and 6 and Table 4; run `placebo_v7.py`
after it, as above. `analise-v7/medidas_por_estrategia.csv` comes from `scripts/fatorial.py`.

## Reproducing the backtests (hundreds of CPU-hours)

Every OHRP and S-OHRP portfolio searches 245 candidate projections, so the backtests are long. Run
them with one BLAS thread per process: on our data, multithreaded linear algebra changes which
candidate wins and makes the results non-deterministic (Section 4.5 of the paper).

```bash
cd sohrp_paper/scripts
./paper.sh valida            # checks the runner against the published results of the dissertation
./paper.sh noite             # main backtest, 17 windows -> sohrp_paper/results/
cd placebo
python -I gera_particoes.py ../../..   # counterfeit partitions -> particoes/ (already included)
./placebo.sh identidade      # the identity partition reproduces the main run
./placebo.sh noite           # P1 to P3
./placebo.sh forte           # O1 to O3 and D25 to D75
cd ../../..
python sohrp_paper/scripts/placebo/analise_placebo.py sohrp_paper/results sohrp_paper/placebo/results . sohrp_paper/placebo/analise
```

`rodar_paper.py` skips a window whose results already exist in `results/`: move the included files
away to recompute them. Outputs go to `sohrp_paper/` (`results/`, `cache/`, `logs/`, `placebo/`);
`OHRP_CLONE` points the runners to another clone of this repository.

`scripts/v7/mede_dmax.py` measures, at every rebalancing date, how many principal components the PCA
keeps (`d_max`) and how often the selected dimension `d` exceeds it.
