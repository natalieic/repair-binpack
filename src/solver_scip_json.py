"""
Modelo de programação inteira mista para o planejamento de equipes de manutenção
de aeronaves (Problema do Empacotamento Extensível), resolvido com o SCIP via pyscipopt

Modelo:
    min  sum_j c_f * y_j + sum_j c_o * o_j
    s.a. sum_j x_ij = 1                      para toda ordem i   
         sum_i d_i x_ij <= T y_j + o_j       para toda equipe j
         o_j <= O_max y_j                    para toda equipe j
         x_ij <= y_j                         para todo i, j   (reforço da relaxação)
         y_j >= y_{j+1}                      para j < m       (quebra de simetria)
         x_ij = 0                            para j > i       (quebra de simetria)
         x_ij, y_j binárias; o_j >= 0

Rodar:
    python src/solver_scip_json.py                                       # todas as instâncias em instancias/base
    python src/solver_scip_json.py instancias/base/n10_s1.json -t 60   # uma instância, limite de 60 s
"""

import argparse
import csv
import json
import math
import time
from pathlib import Path

from pyscipopt import Model, quicksum

from caminhos import INSTANCIAS_BASE, RESULTADOS


def limite_superior_blocos(duracoes, capacidade):
    """Número de equipes usadas por um first-fit decreasing sem hora extra

    Solução viável com custo c_f * m_ffd. Qualquer solução com mais de
    m_ffd equipes custa pelo menos c_f * (m_ffd + 1), então a solução ótima
    nunca usa mais do que m_ffd equipes. Por isso podemos criar só m_ffd equipes
    no modelo em vez de n, sem perda de otimalidade.
    """
    livres = []
    for d in sorted(duracoes, reverse=True):
        for k, folga in enumerate(livres):
            if d <= folga:
                livres[k] -= d
                break
        else:
            livres.append(capacidade - d)
    return len(livres)


def construir_modelo(inst, m=None):
    d = inst["duracoes"]
    T = inst["duracao_bloco"]
    O_max = inst["hora_extra_max"]
    c_f = inst["custo_bloco"]
    c_o = inst["custo_hora_extra"]
    n = len(d)

    if any(di > T + O_max for di in d):
        raise ValueError("Ordem maior que T + O_max: instância inviável.")
    if m is None:
        m = limite_superior_blocos(d, T)

    I, J = range(n), range(m)
    modelo = Model(f"equipes_{inst['nome']}")

    # Variáveis. x_ij só existe para j <= i (quebra de simetria por índice).
    y = {j: modelo.addVar(vtype="B", name=f"y_{j}") for j in J}
    o = {j: modelo.addVar(vtype="C", lb=0.0, name=f"o_{j}") for j in J}
    x = {(i, j): modelo.addVar(vtype="B", name=f"x_{i}_{j}")
         for i in I for j in J if j <= i}

    # FUNÇAO OBJETIVO -> custo fixo das equipes escaladas + custo da hora extra
    modelo.setObjective(quicksum(c_f * y[j] for j in J) +
                        quicksum(c_o * o[j] for j in J), "minimize")

    # RESTRIÇÕES
    # (1) cada ordem é alocada a exatamente uma equipe
    for i in I:
        modelo.addCons(quicksum(x[i, j] for j in J if j <= i) == 1, name=f"atrib_{i}")

    # (2) Jornada regular da equipe mais a hora extra (capacidade estendida)
    for j in J:
        modelo.addCons(quicksum(d[i] * x[i, j] for i in I if j <= i)
                       <= T * y[j] + o[j], name=f"cap_{j}")

    # (3) hora extra só em equipe escalada e limitada a O_max
    for j in J:
        modelo.addCons(o[j] <= O_max * y[j], name=f"he_max_{j}")

    # (4) ordem só em equipe escalada (desigualdade de reforço)
    for (i, j), var in x.items():
        modelo.addCons(var <= y[j], name=f"abre_{i}_{j}")

    # (5) equipes escaladas em ordem
    for j in range(m - 1):
        modelo.addCons(y[j] >= y[j + 1], name=f"ordem_{j}")

    return modelo, x, y, o, m


def extrair_solucao(modelo, inst, x, y, o, m):
    """Lê a melhor solução encontrada como lista de equipes (índices das ordens)"""
    if modelo.getNSols() == 0:
        return None
    sol = modelo.getBestSol()
    blocos = [[] for _ in range(m)]
    for (i, j), var in x.items():
        if modelo.getSolVal(sol, var) > 0.5:
            blocos[j].append(i)
    return [b for b in blocos if b]


def verificar(inst, blocos):
    """Verifica viabilidade e custo recalculado, independente do solver"""
    d, T, O_max = inst["duracoes"], inst["duracao_bloco"], inst["hora_extra_max"]
    alocadas = sorted(i for b in blocos for i in b)
    assert alocadas == list(range(len(d))), "ordem faltando ou repetida"
    hora_extra = 0
    for b in blocos:
        carga = sum(d[i] for i in b)
        assert carga <= T + O_max, f"equipe excede T + O_max ({carga} min)"
        hora_extra += max(0, carga - T)
    custo = len(blocos) * inst["custo_bloco"] + hora_extra * inst["custo_hora_extra"]
    return custo, hora_extra


def resolver(caminho, limite_tempo=300, silencioso=True, m=None):
    inst = json.loads(Path(caminho).read_text())
    modelo, x, y, o, m = construir_modelo(inst, m)
    modelo.setParam("limits/time", limite_tempo)
    if silencioso:
        modelo.hideOutput()

    inicio = time.perf_counter()
    modelo.optimize()
    tempo = time.perf_counter() - inicio

    status = modelo.getStatus()
    blocos = extrair_solucao(modelo, inst, x, y, o, m)
    linha = {
        "instancia": inst["nome"],
        "n": inst["n"],
        "blocos_no_modelo": m,
        "status": status,
        "objetivo": None,
        "limitante_dual": round(modelo.getDualbound(), 2),
        "gap_%": None,
        "tempo_s": round(tempo, 2),
        "blocos_usados": None,
        "hora_extra_min": None,
        "nos": modelo.getNNodes(),
        "limite_inferior_blocos": math.ceil(sum(inst["duracoes"]) /
                                            (inst["duracao_bloco"] + inst["hora_extra_max"])),
    }
    if blocos is not None:
        custo, hora_extra = verificar(inst, blocos)
        obj = modelo.getObjVal()
        assert custo <= obj + 1e-4 * max(1.0, abs(obj)), "custo verificado maior que o do solver"
        linha.update({
            "objetivo": round(obj, 2),
            "gap_%": round(100 * modelo.getGap(), 4),
            "blocos_usados": len(blocos),
            "hora_extra_min": round(hora_extra, 2),
        })
    return linha, blocos


def main():
    ap = argparse.ArgumentParser(description="Resolve as instâncias com o SCIP.")
    ap.add_argument("instancias", nargs="*", help="arquivos JSON (padrão: instancias/base/*.json)")
    ap.add_argument("-t", "--tempo", type=float, default=300, help="limite de tempo em segundos")
    ap.add_argument("-o", "--saida", default=str(RESULTADOS / "scip.csv"))
    ap.add_argument("--log", action="store_true", help="mostra o log do SCIP")
    args = ap.parse_args()

    ordem = {"P": 0, "M": 1, "G": 2}
    arquivos = args.instancias or sorted(
        map(str, INSTANCIAS_BASE.glob("*.json")),
        key=lambda p: (ordem.get(Path(p).stem[0], 9), Path(p).stem))

    linhas = []
    for arq in arquivos:
        linha, _ = resolver(arq, args.tempo, silencioso=not args.log)
        linhas.append(linha)
        print(f"{linha['instancia']:>3} n={linha['n']:>3} | {linha['status']:<10} "
              f"obj={linha['objetivo']} dual={linha['limitante_dual']} "
              f"gap={linha['gap_%']}% tempo={linha['tempo_s']}s "
              f"blocos={linha['blocos_usados']} HE={linha['hora_extra_min']} min")

    with open(args.saida, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(linhas[0]))
        w.writeheader()
        w.writerows(linhas)
    print(f"Resultados salvos em {args.saida}")


if __name__ == "__main__":
    main()
