#!/usr/bin/env bash
# Placebo de setores do S-OHRP, em lote.
#   ./placebo.sh identidade   P0 (sem embaralhar) na 1a data de WL 1,0: tem de reproduzir a rodada real
#                             (exige a rodada principal, ../../paper.sh, ja feita)
#   ./placebo.sh piloto       P1 na 1a data de WL 0,2 e 5,0
#   ./placebo.sh noite        P1..P3 nas 17 janelas: pesos, simulacao e conferencia
#   ./placebo.sh piloto_forte O1 e D50 na 1a data de WL 0,2 e 5,0 (particoes/ do gera_particoes.py)
#   ./placebo.sh forte        O1 O2 O3 D25 D50 D75 nas 17 janelas (mesmo fluxo do noite)
# Variaveis: PY (padrao "python"), P (processos em paralelo, padrao 18), N (workers por janela,
#            padrao 20), PERMS (padrao "1 2 3"), REAL (pasta da rodada principal, padrao ../..).
# Saidas em ../../placebo/{cache,results}/ e ../../logs/.
set -u
cd "$(dirname "$0")"
PY=${PY:-python}
P=${P:-18}
N=${N:-20}
PERMS=${PERMS:-"1 2 3"}
REAL=${REAL:-../..}
LOGS=../../logs
mkdir -p "$LOGS"
JANELAS="5.0 4.5 4.0 3.5 3.0 2.5 2.0 1.8 1.6 1.5 1.4 1.2 1.0 0.8 0.6 0.4 0.2"   # longas primeiro

roda_pesos() { xargs -P "$P" -L 1 sh -c 'nice -n 10 "$0" -I rodar_placebo.py pesos $1 $2 $3 $4 > ../../logs/pesos_P$1_wl$2_w$3.log 2>&1 || echo "ERRO pesos $1 $2 $3"' "$PY"; }
roda_simular() { xargs -P 6 -L 1 sh -c 'nice -n 10 "$0" -I rodar_placebo.py simular $1 $2 > ../../logs/simular_P$1_wl$2.log 2>&1 || echo "ERRO simular $1 $2"' "$PY"; }

case "${1:-}" in
  identidade)
    echo "INICIO identidade $(date)"
    nice -n 10 "$PY" -I rodar_placebo.py pesos 0 1.0 0 89 > "$LOGS"/identidade.log 2>&1 || echo "ERRO identidade"
    grep -E "setor trocado|hp=" "$LOGS"/identidade.log
    nice -n 10 "$PY" -I confere_placebo.py identidade "$REAL"
    echo "FIM identidade $(date)"
    ;;
  piloto)
    echo "INICIO piloto $(date)"
    printf '1 0.2 0 89\n1 5.0 0 89\n' | xargs -P 2 -L 1 sh -c 'nice -n 10 "$0" -I rodar_placebo.py pesos $1 $2 $3 $4 > ../../logs/piloto_wl$2.log 2>&1 || echo "ERRO piloto $2"' "$PY"
    grep -h -E "setor trocado|hp=" "$LOGS"/piloto_wl*.log
    rm -rf ../../placebo/cache/P1     # o piloto usa N=89; a noite usa outra divisao de workers
    echo "FIM piloto $(date)"
    ;;
  piloto_forte)
    echo "INICIO piloto_forte $(date)"
    printf 'O1 0.2 0 89\nO1 5.0 0 89\nD50 0.2 0 89\nD50 5.0 0 89\n' | xargs -P 4 -L 1 sh -c 'nice -n 10 "$0" -I rodar_placebo.py pesos $1 $2 $3 $4 > ../../logs/piloto_$1_wl$2.log 2>&1 || echo "ERRO piloto $1 $2"' "$PY"
    grep -h -E "setor trocado|hp=" "$LOGS"/piloto_O1_wl*.log "$LOGS"/piloto_D50_wl*.log
    rm -rf ../../placebo/cache/O1 ../../placebo/cache/D50
    echo "FIM piloto_forte $(date)"
    ;;
  forte)
    PERMS=${PERMS_FORTE:-"O1 O2 O3 D25 D50 D75"}
    ;&
  noite)
    echo "INICIO noite $(date) P=$P N=$N PERMS=$PERMS"
    { for p in $PERMS; do for wl in $JANELAS; do for i in $(seq 0 $((N-1))); do echo "$p $wl $i $N"; done; done; done; } | roda_pesos
    echo "pesos terminados $(date)"
    { for p in $PERMS; do for wl in $JANELAS; do echo "$p $wl"; done; done; } | roda_simular
    echo "simulacao terminada $(date)"
    nice -n 10 "$PY" -I confere_placebo.py final $PERMS
    echo "FIM noite $(date)"
    ;;
  *) echo "uso: $0 identidade|piloto|noite|piloto_forte|forte"; exit 1 ;;
esac
