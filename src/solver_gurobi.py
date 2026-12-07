"""
Planejamento de equipes de manutencao de aeronaves como Problema do
Empacotamento Extensivel, resolvido com o Gurobi.

Uso:
    python src/solver_gurobi.py                  # roda o conjunto padrao de instancias
    python src/solver_gurobi.py --n 20 40 --seeds 1 2 --time-limit 300

Gera resultados/gurobi.csv com status, custo, numero de equipes, hora extra,
tempo e gap de cada instancia.
"""

import argparse
import csv
import math
import random
import time

import gurobipy as gp
from gurobipy import GRB

from caminhos import RESULTADOS

# ---------------------------------------------------------------
# Parametros do problema (Secao 2 do relatorio)
# ---------------------------------------------------------------
T = 480          # jornada regular de uma equipe, em minutos (8 h)
O_MAX = 120      # hora extra maxima por equipe, em minutos (2 h, CLT art. 59)

# Custos por equipe. Supoe-se uma equipe de 4 tecnicos a R$ 50/h cada.
TECNICOS_POR_EQUIPE = 4
SALARIO_HORA = 50.0
CUSTO_MINUTO_REGULAR = TECNICOS_POR_EQUIPE * SALARIO_HORA / 60   # R$/min da equipe
C_F = CUSTO_MINUTO_REGULAR * T                                    # custo fixo de escalar
C_O = 1.5 * CUSTO_MINUTO_REGULAR                                  # adicional de 50% (CF art. 7, XVI)

# Distribuicao dos tempos de execucao das ordens de servico (lognormal).
DURACAO_MEDIA = 90.0     # minutos
DURACAO_CV = 0.6         # coeficiente de variacao
DURACAO_MIN = 15


STATUS = {
    GRB.OPTIMAL: "otima",
    GRB.TIME_LIMIT: "limite de tempo",
    GRB.INFEASIBLE: "infactivel",
    GRB.INF_OR_UNBD: "infactivel ou ilimitado",
    GRB.INTERRUPTED: "interrompida",
    GRB.MEM_LIMIT: "limite de memoria",
}


# ---------------------------------------------------------------
# Instancias
# ---------------------------------------------------------------
def gerar_instancia(n, seed):
    """Gera n tempos de execucao inteiros, ordenados de forma decrescente.

    A ordenacao decrescente combina com a restricao de quebra de simetria
    x_ij = 0 para j > i, deixando as ordens mais longas nas primeiras equipes.
    """
    rng = random.Random(seed)
    sigma2 = math.log(1 + DURACAO_CV ** 2)
    mu = math.log(DURACAO_MEDIA) - sigma2 / 2
    d = []
    for _ in range(n):
        x = round(rng.lognormvariate(mu, math.sqrt(sigma2)))
        d.append(min(max(x, DURACAO_MIN), T + O_MAX))   # garante d_i <= T + O_max
    return sorted(d, reverse=True)


def first_fit_decreasing(d, capacidade):
    """Numero de equipes usado pelo FFD sem hora extra (define m)."""
    cargas = []
    for di in sorted(d, reverse=True):
        for k, carga in enumerate(cargas):
            if carga + di <= capacidade:
                cargas[k] += di
                break
        else:
            cargas.append(di)
    return len(cargas)


# ---------------------------------------------------------------
# Modelo
# ---------------------------------------------------------------
def resolver(d, time_limit=600, threads=0, mem_gb=0, verbose=False):
    n = len(d)
    # Uma ordem com d_i > T fica sozinha em uma equipe no FFD, e a hora extra
    # dela e inevitavel em qualquer solucao, entao m continua valido (mesmo
    # calculo de solver_scip_json.limite_superior_blocos).
    m = first_fit_decreasing(d, T)
    I = range(n)
    J = range(m)

    modelo = gp.Model("empacotamento_extensivel")
    modelo.Params.OutputFlag = 1 if verbose else 0
    modelo.Params.TimeLimit = time_limit
    if threads:
        modelo.Params.Threads = threads
    if mem_gb:
        modelo.Params.MemLimit = mem_gb   # em GB; para com status MEM_LIMIT

    # Variaveis. A restricao (7), x_ij = 0 para j > i, e aplicada nao criando
    # essas variaveis, o que equivale a fixa-las em zero.
    y = modelo.addVars(J, vtype=GRB.BINARY, name="y")
    x = modelo.addVars(((i, j) for i in I for j in J if j <= i),
                       vtype=GRB.BINARY, name="x")
    o = modelo.addVars(J, lb=0.0, name="o")

    # (1) Funcao objetivo
    modelo.setObjective(C_F * y.sum() + C_O * o.sum(), GRB.MINIMIZE)

    # (2) Cada ordem e executada por exatamente uma equipe
    modelo.addConstrs((x.sum(i, "*") == 1 for i in I), name="atribuicao")

    # (3) Capacidade com hora extra
    modelo.addConstrs(
        (gp.quicksum(d[i] * x[i, j] for i in I if j <= i) <= T * y[j] + o[j]
         for j in J), name="capacidade")

    # (4) Limite de hora extra
    modelo.addConstrs((o[j] <= O_MAX * y[j] for j in J), name="horaextra")

    # (5) Reforco da relaxacao linear
    modelo.addConstrs((x[i, j] <= y[j] for i in I for j in J if j <= i),
                      name="reforco")

    # (6) Equipes escaladas em ordem
    modelo.addConstrs((y[j] >= y[j + 1] for j in J if j + 1 < m), name="ordem")

    inicio = time.perf_counter()
    modelo.optimize()
    tempo = time.perf_counter() - inicio

    resultado = {
        "n": n,
        "m": m,
        "status": STATUS.get(modelo.Status, str(modelo.Status)),
        "custo": None,
        "equipes": None,
        "hora_extra_total": None,
        "bound": None,
        "gap_%": None,
        "tempo_s": round(tempo, 3),
        "nos": int(modelo.NodeCount),
    }
    if modelo.SolCount > 0:
        resultado["custo"] = round(modelo.ObjVal, 2)
        resultado["equipes"] = int(round(sum(y[j].X for j in J)))
        resultado["hora_extra_total"] = round(sum(o[j].X for j in J), 1)
        resultado["bound"] = round(modelo.ObjBound, 2)
        resultado["gap_%"] = round(100 * modelo.MIPGap, 4)
        resultado["alocacao"] = {
            j: [i for i in I if j <= i and x[i, j].X > 0.5]
            for j in J if y[j].X > 0.5
        }
    return resultado


# ---------------------------------------------------------------
# Execucao
# ---------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, nargs="+", default=[10, 20, 40, 60, 80])
    parser.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3])
    parser.add_argument("--time-limit", type=float, default=600)
    parser.add_argument("--threads", type=int, default=0)
    parser.add_argument("--mem-gb", type=float, default=0, help="limite de memoria (GB)")
    parser.add_argument("--saida", default=str(RESULTADOS / "gurobi.csv"))
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()

    print(f"T={T} min, O_max={O_MAX} min, c_f={C_F:.2f}, c_o={C_O:.2f}/min")
    colunas = ["n", "seed", "m", "status", "custo", "equipes",
               "hora_extra_total", "bound", "gap_%", "tempo_s", "nos"]
    linhas = []
    for n in args.n:
        for seed in args.seeds:
            d = gerar_instancia(n, seed)
            r = resolver(d, args.time_limit, args.threads, args.mem_gb, args.verbose)
            r["seed"] = seed
            linhas.append(r)
            print(f"n={n:4d} seed={seed}  m={r['m']:3d}  {r['status']:16s} "
                  f"custo={r['custo']}  equipes={r['equipes']}  "
                  f"HE={r['hora_extra_total']}  gap={r['gap_%']}%  "
                  f"t={r['tempo_s']}s")

    with open(args.saida, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=colunas, extrasaction="ignore")
        w.writeheader()
        w.writerows(linhas)
    print(f"Resultados salvos em {args.saida}")


if __name__ == "__main__":
    main()
