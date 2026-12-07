"""
Planejamento de equipes de manutencao de aeronaves como Problema do
Empacotamento Extensivel, resolvido com o SCIP (via PySCIPOpt).

Mesmo modelo, mesmos parametros e mesmas instancias de solver_gurobi.py,
para que os resultados dos dois solvers possam ser comparados diretamente.

Uso:
    python src/solver_scip.py                    # mesmo conjunto usado no Gurobi
    python src/solver_scip.py --n 20 40 --seeds 1 2 --time-limit 300

Gera resultados/scip_gerador.csv com as mesmas colunas de resultados/gurobi.csv:
status, custo, numero de equipes, hora extra, limitante, gap, tempo e nos.
"""

import argparse
import csv
import math
import random
import time

from pyscipopt import Model, quicksum

from caminhos import RESULTADOS

# ---------------------------------------------------------------
# Parametros do problema (Secao 2 do relatorio) -- identicos ao Gurobi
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

# Tolerancia relativa de gap. O Gurobi para com MIPGap = 1e-4 por padrao,
# enquanto o SCIP usa 0; igualamos para que "otima" signifique o mesmo
# nos dois solvers.
GAP_RELATIVO = 1e-4

STATUS = {
    "optimal": "otima",
    "timelimit": "limite de tempo",
    "infeasible": "infactivel",
    "inforunbd": "infactivel ou ilimitado",
    "userinterrupt": "interrompida",
    "gaplimit": "otima",   # parou pela tolerancia de gap, como o Gurobi
}


# ---------------------------------------------------------------
# Instancias (mesmo gerador e mesmas sementes do solver_gurobi.py)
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
def resolver(d, time_limit=600, verbose=False):
    n = len(d)
    if any(di > T for di in d):
        # FFD sem hora extra so funciona se cada ordem cabe na jornada regular;
        # caso contrario usa m = n.
        m = n
    else:
        m = first_fit_decreasing(d, T)
    I = range(n)
    J = range(m)

    modelo = Model("empacotamento_extensivel")
    if not verbose:
        modelo.hideOutput()
    modelo.setParam("limits/time", time_limit)
    modelo.setParam("limits/gap", GAP_RELATIVO)

    # Variaveis. A restricao (7), x_ij = 0 para j > i, e aplicada nao criando
    # essas variaveis, o que equivale a fixa-las em zero.
    y = {j: modelo.addVar(vtype="B", name=f"y_{j}") for j in J}
    x = {(i, j): modelo.addVar(vtype="B", name=f"x_{i}_{j}")
         for i in I for j in J if j <= i}
    o = {j: modelo.addVar(vtype="C", lb=0.0, name=f"o_{j}") for j in J}

    # (1) Funcao objetivo
    modelo.setObjective(quicksum(C_F * y[j] for j in J)
                        + quicksum(C_O * o[j] for j in J), "minimize")

    # (2) Cada ordem e executada por exatamente uma equipe
    for i in I:
        modelo.addCons(quicksum(x[i, j] for j in J if j <= i) == 1,
                       name=f"atribuicao_{i}")

    # (3) Capacidade com hora extra
    for j in J:
        modelo.addCons(quicksum(d[i] * x[i, j] for i in I if j <= i)
                       <= T * y[j] + o[j], name=f"capacidade_{j}")

    # (4) Limite de hora extra
    for j in J:
        modelo.addCons(o[j] <= O_MAX * y[j], name=f"horaextra_{j}")

    # (5) Reforco da relaxacao linear
    for (i, j), var in x.items():
        modelo.addCons(var <= y[j], name=f"reforco_{i}_{j}")

    # (6) Equipes escaladas em ordem
    for j in range(m - 1):
        modelo.addCons(y[j] >= y[j + 1], name=f"ordem_{j}")

    inicio = time.perf_counter()
    modelo.optimize()
    tempo = time.perf_counter() - inicio

    status = modelo.getStatus()
    resultado = {
        "n": n,
        "m": m,
        "status": STATUS.get(status, status),
        "custo": None,
        "equipes": None,
        "hora_extra_total": None,
        "bound": None,
        "gap_%": None,
        "tempo_s": round(tempo, 3),
        "nos": int(modelo.getNNodes()),
    }
    if modelo.getNSols() > 0:
        sol = modelo.getBestSol()
        obj = modelo.getSolObjVal(sol)
        bound = modelo.getDualbound()
        resultado["custo"] = round(obj, 2)
        resultado["equipes"] = int(round(sum(modelo.getSolVal(sol, y[j]) for j in J)))
        resultado["hora_extra_total"] = round(
            sum(modelo.getSolVal(sol, o[j]) for j in J), 1)
        resultado["bound"] = round(bound, 2)
        # Gap calculado como no Gurobi: |obj - bound| / |obj|
        # (o getGap() do SCIP divide pelo menor dos dois valores).
        resultado["gap_%"] = round(100 * abs(obj - bound) / max(abs(obj), 1e-10), 4)
        resultado["alocacao"] = {
            j: [i for i in I if j <= i and modelo.getSolVal(sol, x[i, j]) > 0.5]
            for j in J if modelo.getSolVal(sol, y[j]) > 0.5
        }
    return resultado


# ---------------------------------------------------------------
# Execucao
# ---------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser()
    # Mesmos tamanhos e sementes de resultados/gurobi.csv
    parser.add_argument("--n", type=int, nargs="+",
                        default=[10, 20, 40, 80, 150, 300])
    parser.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3])
    parser.add_argument("--time-limit", type=float, default=600)
    parser.add_argument("--saida", default=str(RESULTADOS / "scip_gerador.csv"))
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()

    print(f"T={T} min, O_max={O_MAX} min, c_f={C_F:.2f}, c_o={C_O:.2f}/min")
    colunas = ["n", "seed", "m", "status", "custo", "equipes",
               "hora_extra_total", "bound", "gap_%", "tempo_s", "nos"]
    linhas = []
    for n in args.n:
        for seed in args.seeds:
            d = gerar_instancia(n, seed)
            r = resolver(d, args.time_limit, args.verbose)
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
