# Planejamento de equipes de manutenção de aeronaves - Programação Matemática

Projeto de SME0110 (ICMC/USP). As ordens de serviço da manutenção noturna são
alocadas a equipes com jornada regular `T = 480` min, até `O_max = 120` min de
hora extra, custo fixo `c_f = R$ 1.600` por equipe escalada e `c_o = R$ 5/min`
de hora extra. É um Problema do Empacotamento Extensível, resolvido de duas formas:

- modelo de programação inteira mista, com Gurobi e SCIP;
- heurística LPT + busca local (método de solução alternativo).

## Instalação

```
pip install -r requirements.txt
```

O Gurobi (`gurobipy`) precisa de licença: a licença restrita do pip não resolve
as instâncias maiores.

## Arquivos

| Arquivo | O que faz |
|---|---|
| `solver_gurobi.py` | Modelo no Gurobi. Gera as instâncias pelo próprio gerador (lognormal, média 90 min, CV 0,6) e grava `resultados_gurobi.csv`. |
| `solver_pyscipopt.py` | O mesmo modelo, gerador e parâmetros no SCIP, com a tolerância de gap do Gurobi (1e-4). |
| `scip_solver.py` | Modelo no SCIP lido de um JSON, com `verificar()`, que recalcula carga, hora extra e custo de uma solução. Gerou `resultados_scip_equiv.csv`. |
| `heuristica.py` | Limitantes inferiores, construção LPT, busca local (mover/trocar) e `resolver()`. |
| `experimentos.py` | Gera as instâncias grandes, roda o SCIP nelas e roda a heurística em todas as instâncias, gravando os CSVs e as figuras. |
| `test_heuristica.py` | Testes da heurística. |
| `instancias_gurobi/` | As 18 instâncias (n ∈ {10, 20, 40, 80, 150, 300}, sementes 1-3). |
| `instancias_grandes/` | n ∈ {500, 1000, 2000}, sementes 1-3, mesmo gerador. |

| Resultado | Conteúdo |
|---|---|
| `resultados_gurobi.csv` | Gurobi nas 18 instâncias (120 s) |
| `resultados_scip_equiv.csv` | SCIP nas 18 instâncias (`scip_solver.py`, 120 s) |
| `resultados_scip_grandes.csv` | SCIP nas instâncias grandes (120 s, limite de 4 GB de memória) |
| `resultados_heuristica.csv` | Heurística em todas as instâncias, com os valores dos solvers e os gaps |
| `resultados_heuristica_por_k.csv` | O que a heurística fez em cada número de equipes k |

## Uso

```
# Solvers nas 18 instâncias
python solver_gurobi.py --n 10 20 40 80 150 300 --seeds 1 2 3 --time-limit 120
python scip_solver.py instancias_gurobi/*.json -t 120 -o resultados_scip_equiv.csv

# Heurística em uma instância
python heuristica.py instancias_gurobi/n150_s1.json

# Experimentos da heurística
python experimentos.py gerar        # instancias_grandes/*.json
python experimentos.py scip         # resultados_scip_grandes.csv
python experimentos.py heuristica   # resultados_heuristica*.csv e figuras/

# Gurobi nas instâncias grandes (precisa de licença)
python solver_gurobi.py --n 500 1000 2000 --seeds 1 2 3 --time-limit 120 \
    --saida resultados_gurobi_grandes.csv

# Testes
python -m unittest test_heuristica -v
```

As figuras (`figuras/*.pdf`) precisam do `matplotlib`. Sem ele, os CSVs são
gravados e as figuras são puladas.
