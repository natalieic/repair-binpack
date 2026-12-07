"""
Experimentos da heuristica LPT + busca local, em tres etapas:

    python src/experimentos.py gerar       # instancias grandes -> instancias/grandes/*.json
    python src/experimentos.py scip        # SCIP nas grandes   -> resultados/scip_grandes.csv
    python src/experimentos.py heuristica  # heuristica em todas -> resultados/heuristica*.csv, resultados/figuras/

gerar
    n = 500, 1000, 2000 com sementes 1, 2, 3, usando o gerador e os parametros
    de solver_scip.py (iguais aos de solver_gurobi.py; o teste confere que
    ele reproduz os JSONs de instancias/base/). Mesmo formato de JSON.

scip
    Roda `solver_scip_json.py <json> -t 120` (a mesma configuracao usada em
    resultados/scip.csv), um processo por instancia, com limite de
    memoria (RLIMIT_AS) para que um modelo grande demais falhe sozinho em vez
    de esgotar a memoria da maquina. Falhas tambem entram no CSV.
    Gurobi (nao disponivel neste ambiente), mesma configuracao de resultados/gurobi.csv:
        python src/solver_gurobi.py --n 500 1000 2000 --seeds 1 2 3 --time-limit 120 \\
            --threads 1 --mem-gb 4 --saida resultados/gurobi_grandes.csv

heuristica
    Roda a heuristica nas 18 instancias de instancias/base/ e nas de
    instancias/grandes/ e junta os resultados ja salvos dos solvers (em resultados/):
        gurobi.csv, scip.csv                  (18 instancias)
        gurobi_grandes.csv, scip_grandes.csv  (grandes, se existirem)
    Grava em resultados/:
        heuristica.csv        uma linha por instancia
        heuristica_por_k.csv  o que aconteceu em cada k
        figuras/heuristica_gap.pdf, figuras/heuristica_tempo.pdf (precisa do matplotlib)
    O tempo da heuristica e o menor de --repeticoes execucoes (o resultado e
    deterministico; so o tempo varia).
"""

import argparse
import csv
import glob
import json
import os
import resource
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from statistics import mean

import heuristica as H
from caminhos import FIGURAS, INSTANCIAS_BASE, INSTANCIAS_GRANDES, RESULTADOS


def ordem(caminho):
    """Ordena nomes n{n}_s{seed} por (n, seed)."""
    n, s = Path(caminho).stem[1:].split("_s")
    return int(n), int(s)


def instancias(pasta):
    return sorted(glob.glob(f"{pasta}/*.json"), key=ordem)


def ler_csv(caminho, chave):
    if not Path(caminho).exists():
        return {}
    with open(caminho) as f:
        return {chave(l): l for l in csv.DictReader(f)}


def gravar_csv(caminho, linhas):
    campos = []
    for l in linhas:
        campos += [c for c in l if c not in campos]
    with open(caminho, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=campos, restval="")
        w.writeheader()
        w.writerows(linhas)
    print(f"{caminho}: {len(linhas)} linhas")


def num(x):
    return float(x) if x not in (None, "") else None


def gap(valor, ref):
    """Gap percentual (valor - ref) / ref."""
    if valor is None or ref in (None, 0):
        return None
    return round(100 * (valor - ref) / ref, 4)


# ---------------------------------------------------------------
# gerar
# ---------------------------------------------------------------
def gerar(args):
    from solver_scip import C_F, C_O, O_MAX, T, gerar_instancia
    INSTANCIAS_GRANDES.mkdir(parents=True, exist_ok=True)
    for n in args.n:
        for seed in args.seeds:
            inst = {"nome": f"n{n}_s{seed}", "semente": seed, "n": n,
                    "duracoes": gerar_instancia(n, seed), "duracao_bloco": T,
                    "hora_extra_max": O_MAX, "custo_bloco": C_F, "custo_hora_extra": C_O}
            caminho = INSTANCIAS_GRANDES / f"{inst['nome']}.json"
            caminho.write_text(json.dumps(inst, indent=2, ensure_ascii=False))
            print(caminho)


# ---------------------------------------------------------------
# scip
# ---------------------------------------------------------------
def scip(args):
    limite = int(args.memoria_gb * 1024 ** 3)
    env = {**os.environ, "OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1"}
    linhas = []
    with tempfile.TemporaryDirectory() as tmp:
        saida = Path(tmp) / "r.csv"
        for arq in args.instancias or instancias(INSTANCIAS_GRANDES):
            inicio = time.perf_counter()
            proc = subprocess.run(
                [sys.executable, str(Path(__file__).with_name("solver_scip_json.py")), arq, "-t", str(args.tempo), "-o", str(saida)],
                preexec_fn=lambda: resource.setrlimit(resource.RLIMIT_AS, (limite, limite)),
                env=env, capture_output=True, text=True)
            if proc.returncode == 0 and saida.exists():
                with open(saida) as f:
                    linha = {**next(csv.DictReader(f)), "erro": ""}
                saida.unlink()
            else:
                erro = (proc.stderr.strip().splitlines() or ["?"])[-1]
                linha = {"instancia": Path(arq).stem, "status": "falhou", "erro": erro}
            linha["tempo_total_processo_s"] = round(time.perf_counter() - inicio, 1)  # inclui montar o modelo
            linhas.append(linha)
            print(f"{linha['instancia']}: {linha['status']} obj={linha.get('objetivo')} "
                  f"dual={linha.get('limitante_dual')} processo={linha['tempo_total_processo_s']}s "
                  f"{linha['erro']}", flush=True)
    gravar_csv(args.saida, linhas)


# ---------------------------------------------------------------
# heuristica
# ---------------------------------------------------------------
COLUNAS = ["instancia", "conjunto", "n", "seed", "m", "k_min", "LB", "k_LB", "LB_reforcado",
           "custo_ffd", "custo_lpt", "equipes_lpt", "custo", "equipes", "hora_extra_total",
           "parada_antecipada", "otimo_provado_lb", "otimo_provado_lb_reforcado",
           "tempo_lpt_s", "tempo_s"]


def rodar(arq, repeticoes):
    inst = H.carregar_instancia(arq)
    rs = [H.resolver(inst) for _ in range(repeticoes)]
    assert all(r["alocacao"] == rs[0]["alocacao"] for r in rs), "heuristica nao deterministica"
    r = rs[0]
    r["tempo_s"] = round(min(x["tempo_s"] for x in rs), 4)
    r["tempo_lpt_s"] = round(min(x["tempo_lpt_s"] for x in rs), 4)
    r["seed"] = inst["semente"]
    return r


def linha_resultado(r, conjunto, gurobi, scip):
    """Uma linha do CSV: heuristica + solvers (se houver) + gaps.

    melhor_dual = maior limitante conhecido (LB reforcado, Gurobi, SCIP).
    Nas 18 instancias atuais o Gurobi provou o otimo, entao tambem ha o gap
    em relacao ao custo do Gurobi.
    """
    l = {c: r.get(c, conjunto if c == "conjunto" else None) for c in COLUNAS}
    l.update({
        "gurobi_status": gurobi.get("status", "nao rodado"),
        "gurobi_custo": num(gurobi.get("custo")),
        "gurobi_bound": num(gurobi.get("bound")),
        "gurobi_tempo_s": num(gurobi.get("tempo_s")),
        "scip_status": scip.get("status", "nao rodado"),
        "scip_custo": num(scip.get("objetivo")),
        "scip_dual": num(scip.get("limitante_dual")),
        "scip_tempo_s": num(scip.get("tempo_s")),
        "scip_erro": scip.get("erro", ""),
    })
    duais = [v for v in (r["LB_reforcado"], l["gurobi_bound"], l["scip_dual"]) if v is not None]
    l["melhor_dual"] = max(duais)
    for nome, valor in (("heur", r["custo"]), ("lpt", r["custo_lpt"]), ("ffd", r["custo_ffd"]),
                        ("gurobi", l["gurobi_custo"]), ("scip", l["scip_custo"])):
        l[f"gap_{nome}_dual_%"] = gap(valor, l["melhor_dual"])
    g = l["gurobi_custo"]
    l["gap_heur_gurobi_%"] = gap(r["custo"], g)
    l["gap_lpt_gurobi_%"] = gap(r["custo_lpt"], g)
    l["gap_ffd_gurobi_%"] = gap(r["custo_ffd"], g)
    # qualidade do LB do Passo 1 em relacao ao custo do Gurobi (positivo = LB abaixo)
    l["lb_igual_gurobi"] = abs(r["LB"] - g) < 1e-6 if g is not None else None
    l["lb_abaixo_gurobi_%"] = gap(g, r["LB"])
    return l


def heuristica(args):
    fontes = [
        ("atual", INSTANCIAS_BASE,
         ler_csv(RESULTADOS / "gurobi.csv", lambda l: (int(l["n"]), int(l["seed"]))),
         ler_csv(RESULTADOS / "scip.csv", lambda l: l["instancia"])),
        ("grande", INSTANCIAS_GRANDES,
         ler_csv(RESULTADOS / "gurobi_grandes.csv", lambda l: (int(l["n"]), int(l["seed"]))),
         ler_csv(RESULTADOS / "scip_grandes.csv", lambda l: l["instancia"])),
    ]
    linhas, por_k = [], []
    for conjunto, pasta, gurobi, scip in fontes:
        for arq in instancias(pasta):
            r = rodar(arq, args.repeticoes)
            por_k += [{"instancia": r["instancia"], **k} for k in r["por_k"]]
            linhas.append(linha_resultado(r, conjunto, gurobi.get((r["n"], r["seed"]), {}),
                                          scip.get(r["instancia"], {})))
    gravar_csv(RESULTADOS / "heuristica.csv", linhas)
    gravar_csv(RESULTADOS / "heuristica_por_k.csv", por_k)
    figuras(linhas)
    resumo(linhas)


def resumo(linhas):
    atual = [l for l in linhas if l["conjunto"] == "atual"]
    grande = [l for l in linhas if l["conjunto"] == "grande"]
    if atual:
        g = [l["gap_heur_gurobi_%"] for l in atual]
        print(f"atuais ({len(atual)}): gap vs Gurobi medio {mean(g):.4f}% max {max(g):.4f}% | "
              f"LB = custo do Gurobi em {sum(l['lb_igual_gurobi'] for l in atual)} | "
              f"heuristica = LB em {sum(l['otimo_provado_lb'] for l in atual)} | "
              f"tempo max {max(l['tempo_s'] for l in atual):.3f}s")
    if grande:
        g = [l["gap_heur_dual_%"] for l in grande]
        print(f"grandes ({len(grande)}): gap vs melhor dual medio {mean(g):.4f}% max {max(g):.4f}% | "
              f"= LB reforcado em {sum(l['otimo_provado_lb_reforcado'] for l in grande)} | "
              f"tempo max {max(l['tempo_s'] for l in grande):.2f}s")


# ---------------------------------------------------------------
# Figuras
# ---------------------------------------------------------------
CORES = ["#257de0", "#f47230", "#00b894"]   # azul, laranja, verde-agua (paleta validada p/ daltonismo)
MARCADORES = ["o", "s", "^"]


def figuras(linhas, pasta=FIGURAS):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib nao instalado: figuras puladas (conda install -n prog_mat matplotlib)")
        return
    Path(pasta).mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.edgecolor": "#9c9c9c",
                         "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.6})
    ns = sorted({l["n"] for l in linhas})

    def media(campo, n):
        v = [l[campo] for l in linhas if l["n"] == n and l.get(campo) is not None]
        return mean(v) if v else None

    # Gap medio por n em relacao ao melhor limitante conhecido.
    fig, ax = plt.subplots(figsize=(7, 3.4))
    largura = 0.26
    for s, (rotulo, campo) in enumerate([("FFD (m equipes, sem hora extra)", "gap_ffd_dual_%"),
                                         ("Só LPT", "gap_lpt_dual_%"),
                                         ("LPT + busca local", "gap_heur_dual_%")]):
        ax.bar([i + (s - 1) * largura for i in range(len(ns))], [media(campo, n) for n in ns],
               width=largura - 0.03, color=CORES[s], label=rotulo, zorder=2)
    ax.set_xticks(range(len(ns)), [str(n) for n in ns])
    ax.set_xlabel("número de ordens de serviço (n)")
    ax.set_ylabel("gap médio (%)")
    ax.set_title("Distância ao melhor limitante inferior conhecido", fontsize=10, loc="left")
    ax.legend(frameon=False, fontsize=9)
    ax.grid(axis="x", visible=False)
    fig.tight_layout()
    fig.savefig(Path(pasta) / "heuristica_gap.pdf")
    plt.close(fig)

    # Tempo medio por n, escala log.
    fig, ax = plt.subplots(figsize=(7, 3.4))
    for s, (rotulo, campo) in enumerate([("LPT + busca local", "tempo_s"),
                                         ("Gurobi (limite 120 s)", "gurobi_tempo_s"),
                                         ("SCIP (limite 120 s)", "scip_tempo_s")]):
        xs = [n for n in ns if media(campo, n) is not None]
        if not xs:
            continue
        ys = [media(campo, n) for n in xs]
        ax.plot(xs, ys, color=CORES[s], marker=MARCADORES[s], markersize=6, linewidth=2,
                label=rotulo, zorder=3)
        ax.annotate(rotulo.split(" (")[0], (xs[-1], ys[-1]), xytext=(6, 0),
                    textcoords="offset points", va="center", fontsize=9, color="#3d3d3d")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xticks(ns, [str(n) for n in ns])
    ax.minorticks_off()
    ax.set_xlabel("número de ordens de serviço (n)")
    ax.set_ylabel("tempo médio (s, escala log)")
    ax.legend(frameon=False, fontsize=9, loc="upper left")
    fig.tight_layout()
    fig.savefig(Path(pasta) / "heuristica_tempo.pdf")
    plt.close(fig)
    print(f"figuras salvas em {pasta}/")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="etapa", required=True)

    p = sub.add_parser("gerar", help="gera instancias/grandes/*.json")
    p.add_argument("--n", type=int, nargs="+", default=[500, 1000, 2000])
    p.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3])
    p.set_defaults(func=gerar)

    p = sub.add_parser("scip", help="roda o SCIP nas instancias grandes")
    p.add_argument("instancias", nargs="*", help="padrao: instancias/grandes/*.json")
    p.add_argument("-t", "--tempo", type=float, default=120)
    p.add_argument("--memoria-gb", type=float, default=4.0)
    p.add_argument("-o", "--saida", default=str(RESULTADOS / "scip_grandes.csv"))
    p.set_defaults(func=scip)

    p = sub.add_parser("heuristica", help="roda a heuristica e grava CSVs e figuras")
    p.add_argument("--repeticoes", type=int, default=3)
    p.set_defaults(func=heuristica)

    args = ap.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
