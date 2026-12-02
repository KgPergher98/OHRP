#!/usr/bin/env bash
# Rodada principal do paper S-OHRP (backtest das estrategias em 17 janelas), em lote.
#   ./paper.sh valida   simula WL 1,0 (exp 1) e 3,0 (exp 2) da dissertacao e confere contra results/ do clone
#   ./paper.sh piloto   1a data de WL 0,2 e 5,0 no ExperimentoPaper
#   ./paper.sh noite    pesos nas 17 janelas, simulacao e conferencia final
# Variaveis: PY (interpretador, padrao "python"), P (processos em paralelo, padrao 18),
#            N (workers por janela, padrao 20). Use uma thread de BLAS por processo (o
#            rodar_paper.py ja fixa isso) e, em maquina compartilhada, nice.
# Saidas em ../results/, ../cache/ e ../logs/ (isto e, em sohrp_paper/).
set -u
cd "$(dirname "$0")"
PY=${PY:-python}
P=${P:-18}
N=${N:-20}
LOGS=../logs
mkdir -p "$LOGS"
JANELAS="5.0 4.5 4.0 3.5 3.0 2.5 2.0 1.8 1.6 1.5 1.4 1.2 1.0 0.8 0.6 0.4 0.2"   # longas primeiro

pesos() { for i in $(seq 0 $((N-1))); do echo "3 $1 $i $N"; done; }
roda_pesos() { xargs -P "$P" -L 1 sh -c 'nice -n 10 "$0" -I rodar_paper.py pesos $1 $2 $3 $4 > ../logs/pesos_e$1_wl$2_w$3.log 2>&1 || echo "ERRO pesos $1 $2 $3"' "$PY"; }
roda_simular() { xargs -P 6 -L 1 sh -c 'nice -n 10 "$0" -I rodar_paper.py simular $1 $2 > ../logs/simular_e$1_wl$2.log 2>&1 || echo "ERRO simular $1 $2"' "$PY"; }

case "${1:-}" in
  valida)
    echo "INICIO valida $(date)"
    printf '1 1.0\n2 3.0\n' | roda_simular
    nice -n 10 "$PY" -I confere.py valida
    echo "FIM valida $(date)"
    ;;
  piloto)
    echo "INICIO piloto $(date)"
    printf '3 0.2 0 89\n3 5.0 0 89\n' | xargs -P 2 -L 1 sh -c 'nice -n 10 "$0" -I rodar_paper.py pesos $1 $2 $3 $4 > ../logs/piloto_wl$2.log 2>&1 || echo "ERRO piloto $2"' "$PY"
    grep -h "hp=" "$LOGS"/piloto_wl*.log
    echo "FIM piloto $(date)"
    ;;
  noite)
    echo "INICIO noite $(date) P=$P N=$N"
    { for wl in $JANELAS; do pesos $wl; done; } | roda_pesos
    echo "pesos terminados $(date)"
    { for wl in $JANELAS; do echo "3 $wl"; done; } | roda_simular
    echo "simulacao terminada $(date)"
    nice -n 10 "$PY" -I confere.py final
    echo "FIM noite $(date)"
    ;;
  *) echo "uso: $0 valida|piloto|noite"; exit 1 ;;
esac
