# Alocação de cirurgias em blocos de sala - Programação Matemática

Modelo de Programação Inteira Mista para o Problema do Empacotamento Extensível, resolvido com o SCIP via PySCIPOpt.

## Instalação

```
pip install -r requirements.txt
```

## Uso

```
python instancias.py              # gera as instâncias em instancias/ (sementes fixas)
python scip_solver.py             # resolve todas, limite de 300 s cada, salva resultados_scip.csv
python scip_solver.py instancias/P1.json -t 60 --log   # uma instância, com o log do SCIP
```

## Arquivos

- `instancias.py`: gera e lê as instâncias (durações lognormais, parâmetros de custo e de bloco).
- `instancias/*.json`: instâncias usadas nos testes (P = pequenas, M = médias, G = grandes).
- `scip_solver.py`: construção do modelo, resolução, extração e verificação independente da solução.
- `resultados_scip.csv`: status, objetivo, limitante dual, gap, tempo, blocos e hora extra por instância.
