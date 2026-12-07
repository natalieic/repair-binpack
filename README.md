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

## Estrutura

```
src/            código
tests/          testes da heurística
instancias/     instâncias em JSON
resultados/     CSVs dos experimentos e figuras do matplotlib
relatorio/      relatório (LaTeX); a pasta compila sozinha no Overleaf
```

| Arquivo | O que faz |
|---|---|
| `src/solver_gurobi.py` | Modelo no Gurobi. Gera as instâncias pelo próprio gerador (lognormal, média 90 min, CV 0,6) e grava `resultados/gurobi.csv`. |
| `src/solver_scip.py` | O mesmo modelo, gerador e parâmetros no SCIP, com a tolerância de gap do Gurobi (1e-4). |
| `src/solver_scip_json.py` | Modelo no SCIP lido de um JSON, com `verificar()`, que recalcula carga, hora extra e custo de uma solução. Gerou `resultados/scip.csv`. |
| `src/heuristica.py` | Limitantes inferiores, construção LPT, busca local (mover/trocar) e `resolver()`. |
| `src/experimentos.py` | Gera as instâncias grandes, roda o SCIP nelas e roda a heurística em todas as instâncias, gravando os CSVs e as figuras. |
| `src/caminhos.py` | Pastas do projeto, para os scripts rodarem de qualquer diretório. |
| `tests/test_heuristica.py` | Testes da heurística. |
| `instancias/base/` | As 18 instâncias (n ∈ {10, 20, 40, 80, 150, 300}, sementes 1-3). |
| `instancias/grandes/` | n ∈ {500, 1000, 2000}, sementes 1-3, mesmo gerador. |

| Resultado (`resultados/`) | Conteúdo |
|---|---|
| `gurobi.csv` | Gurobi nas 18 instâncias (120 s, 1 núcleo, 4 GB) |
| `gurobi_grandes.csv` | Gurobi nas instâncias grandes (mesma configuração) |
| `scip.csv` | SCIP nas 18 instâncias (`solver_scip_json.py`, 120 s) |
| `scip_grandes.csv` | SCIP nas instâncias grandes (120 s, limite de 4 GB de memória) |
| `heuristica.csv` | Heurística em todas as instâncias, com os valores dos solvers e os gaps |
| `heuristica_por_k.csv` | O que a heurística fez em cada número de equipes k |
| `figuras/` | Gap e tempo da heurística por n (`experimentos.py heuristica`) |

## Uso

Os comandos abaixo são rodados da raiz do repositório.

```
# Solvers nas 18 instâncias
python src/solver_gurobi.py --n 10 20 40 80 150 300 --seeds 1 2 3 --time-limit 120 \
    --threads 1 --mem-gb 4
python src/solver_scip_json.py instancias/base/*.json -t 120

# Heurística em uma instância
python src/heuristica.py instancias/base/n150_s1.json

# Experimentos da heurística
python src/experimentos.py gerar        # instancias/grandes/*.json
python src/experimentos.py scip         # resultados/scip_grandes.csv
python src/experimentos.py heuristica   # resultados/heuristica*.csv e resultados/figuras/

# Gurobi nas instâncias grandes (precisa de licença)
python src/solver_gurobi.py --n 500 1000 2000 --seeds 1 2 3 --time-limit 120 \
    --threads 1 --mem-gb 4 --saida resultados/gurobi_grandes.csv

# Testes
python -m unittest discover tests -v
```

As figuras de `resultados/figuras/` precisam do `matplotlib`. Sem ele, os CSVs
são gravados e as figuras são puladas.

## Relatório

`relatorio/relatorio.tex` inclui `tabela_resultados.tex`, `tabela_heuristica.tex`
e `graficos.pdf`, gerados por `relatorio/graficos.tex` a partir dos CSVs de
`resultados/`. Quando os CSVs mudarem, gere-os de novo:

```
cd relatorio && pdflatex graficos.tex
```

Depois disso, a pasta `relatorio/` compila sozinha (no Overleaf, por exemplo).
