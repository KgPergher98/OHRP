# Registro da margem δ do teste de equivalência do retorno médio (T1)

Este diretório guarda a margem δ do teste T1 do artigo S-OHRP. O T1 é um teste de equivalência (TOST) da
diferença de retorno aritmético médio, líquido de custos, entre o S-OHRP sob a partição setorial (π_EX) e
sob as partições falsas P1–P3 e O1–O3.

O commit que traz `delta_registro.json` é o registro de que a margem foi fixada **antes** de qualquer
contraste com π_EX. O modo teste do script só roda depois dele.

## Regra

- O script é `sohrp_paper/scripts/placebo/testes_retorno.py`, no modo `cego`. Ele lê apenas P1–P3 e O1–O3 e
  não abre os arquivos de π_EX nem do OHRP.
- Os contrastes placebo têm a mesma forma dos contrastes de H2: Pj contra a média das outras P, Pj contra
  a média das O, e os análogos de cada Oj.
- Para cada contraste, δ_min = (z_0,95 + z_0,90) × SE do bootstrap. O bootstrap é circular, com blocos de 4
  períodos de manutenção, B = 10.000 e semente 20261215.
- δ é o maior δ_min nas 17 janelas, arredondado para cima a 0,05 p.p. a.a.

## Resultado

δ = **1,55 p.p. a.a.** (o maior δ_min é 1,50002).

## O que já tinha sido visto e o que mudou

- Os autores já tinham visto o Sharpe e a volatilidade das comparações (Tabelas 4 e 5), mas não o retorno
  médio com π_EX.
- A primeira versão da regra usava 3 janelas primárias (0,6, 1,6 e 3,5 anos) e dava δ = 2,45.
- Em 18/12/2026, ainda sem nenhum contraste com π_EX, a análise principal passou às 17 janelas. O motivo é
  que a média delas reduz o SE do bootstrap de cerca de 0,95 (uma janela) para 0,23 a 0,51, de modo que as
  janelas não são redundantes, e as 17 são comparáveis com a Tabela 5. As 3 janelas primárias ficam como
  robustez.
- `te_placebo.csv` traz os dois conjuntos.
