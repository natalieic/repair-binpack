"""
Heuristica LPT + busca local para o planejamento de equipes de manutencao
de aeronaves (Problema do Empacotamento Extensivel com custo fixo e limite
de hora extra).

    min  c_f * (equipes escaladas) + c_o * (hora extra total)
    s.a. carga de cada equipe <= T + O_max

Para cada numero de equipes k = k_min..m:
  1. LPT: ordens da mais longa para a mais curta, cada uma para a equipe
     menos carregada no momento;
  2. busca local por primeira descida com as vizinhancas "mover" (uma ordem
     muda de equipe) e "trocar" (duas ordens de equipes diferentes trocam),
     avaliando hora extra total + penalidade para carga > T + O_max;
  3. parada antecipada quando a hora extra chega a max(0, D - kT, E), um
     limitante para a hora extra com k equipes (E = sum_i max(0, d_i - T)).
Devolve o k de menor custo. Toda solucao final e conferida com verificar()
de solver_scip_json.py.

T, O_max, c_f e c_o sao lidos do JSON da instancia.

Uso:
    python src/heuristica.py instancias/base/n150_s1.json
    python src/heuristica.py instancias/base/*.json
"""

import argparse
import heapq
import json
import math
import time
from pathlib import Path

# Reaproveita o FFD (define m) e o verificador independente do SCIP.
from solver_scip_json import limite_superior_blocos, verificar


def carregar_instancia(caminho):
    return json.loads(Path(caminho).read_text())


def parametros(inst):
    """(d, T, O_max, c_f, c_o) da instancia."""
    return (inst["duracoes"], inst["duracao_bloco"], inst["hora_extra_max"],
            inst["custo_bloco"], inst["custo_hora_extra"])


# ---------------------------------------------------------------
# Limitantes
# ---------------------------------------------------------------
def k_minimo(inst):
    d, T, O_max, _, _ = parametros(inst)
    return math.ceil(sum(d) / (T + O_max))


def custo_ffd(inst, m):
    """Custo da solucao FFD com capacidade T (c_f * m se nenhuma d_i > T).

    Uma ordem com d_i > T fica sozinha em uma equipe no FFD, entao a hora
    extra da solucao FFD e a soma de d_i - T dessas ordens.
    """
    d, T, _, c_f, c_o = parametros(inst)
    return c_f * m + c_o * sum(max(0, di - T) for di in d)


def hora_extra_minima(inst, k, reforcado=True):
    """Limitante para a hora extra total de qualquer solucao com k equipes.

    - D - kT: a carga que nao cabe nas jornadas regulares;
    - E = sum_i max(0, d_i - T) (reforco): a hora extra de uma equipe e pelo
      menos a soma de d_i - T das ordens maiores que T que ela recebe, pois
      L - T >= sum_{i longa} d_i - T >= sum_{i longa} (d_i - T).
    """
    d, T, _, _, _ = parametros(inst)
    base = max(0, sum(d) - k * T)
    if not reforcado:
        return base
    return max(base, sum(max(0, di - T) for di in d))


def limitante_inferior(inst, m, reforcado=False):
    """LB = min_{k = k_min..m} c_f*k + c_o*max(0, D - kT)   (reforcado=False)
    ou o mesmo com max(0, D - kT, E) no lugar da hora extra (reforcado=True).

    Devolve (LB, k que atinge o minimo).
    """
    _, _, _, c_f, c_o = parametros(inst)
    return min((c_f * k + c_o * hora_extra_minima(inst, k, reforcado), k)
               for k in range(k_minimo(inst), m + 1))


# ---------------------------------------------------------------
# Construcao
# ---------------------------------------------------------------
def lpt(d, k):
    """Longest Processing Time: ordem mais longa -> equipe menos carregada.

    Empates sao desfeitos pelo indice (ordem e equipe): e deterministica.
    Devolve (equipes, cargas), com equipes[j] = indices das ordens da equipe j.
    """
    equipes = [[] for _ in range(k)]
    cargas = [0] * k
    heap = [(0, j) for j in range(k)]
    for i in sorted(range(len(d)), key=lambda i: (-d[i], i)):
        _, j = heapq.heappop(heap)
        equipes[j].append(i)
        cargas[j] += d[i]
        heapq.heappush(heap, (cargas[j], j))
    return equipes, cargas


# ---------------------------------------------------------------
# Busca local
# ---------------------------------------------------------------
def busca_local(d, equipes, cargas, T, O_max, alvo):
    """Primeira descida com as vizinhancas mover e trocar (altera no lugar).

    Avaliacao f = sum_j g(L_j), com g(L) = max(0, L-T) + P*max(0, L-T-O_max).
    P = D + 1 e maior que qualquer hora extra possivel, entao reduzir o
    excesso sobre T + O_max sempre tem prioridade.

    Um movimento so muda as duas equipes envolvidas, e o delta e calculado
    com as duas cargas. Se nenhuma das duas esta acima de T, g = 0 antes e
    g >= 0 depois, entao o movimento nao melhora. Por isso basta examinar
    movimentos que tiram carga de uma equipe com L > T: mover uma ordem dela
    ou troca-la por uma ordem menor de outra equipe. Isso nao perde nenhum
    movimento de melhora.

    As equipes sao percorridas em ciclo. Depois de uma melhora a mesma
    equipe e examinada de novo, e a busca termina quando k equipes seguidas
    nao tem movimento de melhora (otimo local para as duas vizinhancas) ou
    quando a hora extra atinge `alvo` sem equipe acima de T + O_max.
    """
    k = len(equipes)
    P = sum(d) + 1
    lim = T + O_max
    estado = {"hora_extra": sum(max(0, L - T) for L in cargas),
              "acima": sum(L > lim for L in cargas), "movimentos": 0, "trocas": 0}

    def g(L):
        return max(0, L - T) + P * max(0, L - lim)

    def nova_carga(j, L):
        estado["hora_extra"] += max(0, L - T) - max(0, cargas[j] - T)
        estado["acima"] += (L > lim) - (cargas[j] > lim)
        cargas[j] = L

    def mover(a):
        """Primeira ordem de a que melhora f ao ir para outra equipe."""
        La = cargas[a]
        for p, i in enumerate(equipes[a]):
            ganho_a = g(La - d[i]) - g(La)
            for b in range(k):
                Lb = cargas[b]
                if b != a and ganho_a + g(Lb + d[i]) - g(Lb) < 0:
                    equipes[b].append(equipes[a].pop(p))
                    nova_carga(a, La - d[i])
                    nova_carga(b, Lb + d[i])
                    estado["movimentos"] += 1
                    return True
        return False

    def trocar(a):
        """Primeira troca de uma ordem de a por uma menor de outra equipe que melhora f."""
        La = cargas[a]
        for p, i in enumerate(equipes[a]):
            for b in range(k):
                if b == a:
                    continue
                Lb = cargas[b]
                base = g(La) + g(Lb)
                for q, j in enumerate(equipes[b]):
                    delta = d[i] - d[j]
                    if delta > 0 and g(La - delta) + g(Lb + delta) < base:
                        equipes[a][p], equipes[b][q] = j, i
                        nova_carga(a, La - delta)
                        nova_carga(b, Lb + delta)
                        estado["trocas"] += 1
                        return True
        return False

    def no_alvo():
        return estado["acima"] == 0 and estado["hora_extra"] == alvo

    a = sem_melhora = 0
    while sem_melhora < k and not no_alvo():
        if cargas[a] > T and (mover(a) or trocar(a)):
            sem_melhora = 0          # reexamina a mesma equipe
        else:
            sem_melhora += 1
            a = (a + 1) % k
    return {"parada_antecipada": no_alvo(),
            "movimentos": estado["movimentos"], "trocas": estado["trocas"]}


# ---------------------------------------------------------------
# Heuristica completa
# ---------------------------------------------------------------
def resolver(inst):
    """Roda a heuristica e devolve um dicionario com a solucao e as medidas."""
    d, T, O_max, c_f, c_o = parametros(inst)
    if any(di > T + O_max for di in d):
        raise ValueError("ordem maior que T + O_max: instancia inviavel")

    def avaliar(k, cargas):
        """(viavel, hora extra, custo) de uma alocacao com k equipes."""
        he = sum(max(0, L - T) for L in cargas)
        return max(cargas) <= T + O_max, he, c_f * k + c_o * he

    inicio = time.perf_counter()
    m = limite_superior_blocos(d, T)
    kmin = k_minimo(inst)
    LB, k_lb = limitante_inferior(inst, m)
    LB_ref, k_lb_ref = limitante_inferior(inst, m, reforcado=True)
    ks = range(kmin, m + 1)

    # 1) LPT para todo k (barato): da o custo "so LPT" e o incumbente inicial.
    lpts = {k: lpt(d, k) for k in ks}
    melhor = None
    for k in ks:
        viavel, he, c = avaliar(k, lpts[k][1])
        if viavel and (melhor is None or c < melhor["custo"]):
            melhor = {"custo": c, "k": k, "hora_extra": he, "equipes": lpts[k][0],
                      "parada_antecipada": he == hora_extra_minima(inst, k)}
    melhor_lpt = dict(melhor) if melhor else None
    tempo_lpt = time.perf_counter() - inicio

    # 2) Busca local para cada k. O alvo e a hora extra minima com k equipes,
    #    max(0, D - kT, E). Pula k cujo limitante c_f*k + c_o*alvo ja nao e
    #    menor que o incumbente: nenhuma solucao com esse k pode melhora-lo.
    por_k = []
    for k in ks:
        alvo = hora_extra_minima(inst, k)
        registro = {"k": k, "alvo_hora_extra": alvo}
        por_k.append(registro)
        if melhor is not None and c_f * k + c_o * alvo >= melhor["custo"]:
            registro["situacao"] = "podado"
            continue
        equipes = [list(e) for e in lpts[k][0]]
        cargas = list(lpts[k][1])
        info = busca_local(d, equipes, cargas, T, O_max, alvo)
        viavel, he, c = avaliar(k, cargas)
        registro.update(info, hora_extra=he, viavel=viavel, custo=c if viavel else None,
                        situacao="busca local" if viavel else "inviavel")
        if viavel and (melhor is None or c < melhor["custo"]):
            melhor = {"custo": c, "k": k, "hora_extra": he, "equipes": equipes,
                      "parada_antecipada": info["parada_antecipada"]}
    tempo = time.perf_counter() - inicio

    if melhor is None:
        raise RuntimeError("nenhum k com solucao viavel")

    # 3) Verificacao independente (solver_scip_json.verificar).
    alocacao = [e for e in melhor["equipes"] if e]
    custo_ver, he_ver = verificar(inst, alocacao)
    assert abs(custo_ver - melhor["custo"]) < 1e-6, (custo_ver, melhor["custo"])
    assert he_ver == melhor["hora_extra"]
    assert len(alocacao) == melhor["k"], "equipe vazia na solucao final"

    return {
        "instancia": inst.get("nome", ""),
        "n": len(d),
        "m": m,
        "k_min": kmin,
        "LB": LB,
        "k_LB": k_lb,
        "LB_reforcado": LB_ref,
        "k_LB_reforcado": k_lb_ref,
        "custo_ffd": custo_ffd(inst, m),
        "custo_lpt": melhor_lpt["custo"] if melhor_lpt else None,
        "equipes_lpt": melhor_lpt["k"] if melhor_lpt else None,
        "custo": melhor["custo"],
        "equipes": melhor["k"],
        "hora_extra_total": melhor["hora_extra"],
        "parada_antecipada": melhor["parada_antecipada"],
        "otimo_provado_lb": abs(melhor["custo"] - LB) < 1e-6,
        "otimo_provado_lb_reforcado": abs(melhor["custo"] - LB_ref) < 1e-6,
        "tempo_lpt_s": tempo_lpt,
        "tempo_s": tempo,
        "por_k": por_k,
        "alocacao": alocacao,
    }


def main():
    ap = argparse.ArgumentParser(description="Heuristica LPT + busca local.")
    ap.add_argument("instancias", nargs="+", help="arquivos JSON")
    args = ap.parse_args()
    for arq in args.instancias:
        r = resolver(carregar_instancia(arq))
        print(f"{r['instancia']:>9} n={r['n']:>4} m={r['m']:>3} "
              f"FFD={r['custo_ffd']:.0f} LPT={r['custo_lpt']:.0f} "
              f"LPT+BL={r['custo']:.0f} (k={r['equipes']}, HE={r['hora_extra_total']}) "
              f"LB={r['LB']:.0f} LBref={r['LB_reforcado']:.0f} "
              f"otimo_provado={r['otimo_provado_lb_reforcado']} t={r['tempo_s']:.3f}s")


if __name__ == "__main__":
    main()
