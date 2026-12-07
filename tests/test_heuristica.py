"""
Testes da heuristica LPT + busca local.

Uso (na raiz do repositorio):
    python -m unittest discover tests -v
"""

import csv
import random
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import heuristica as H  # noqa: E402
from caminhos import INSTANCIAS_BASE, RESULTADOS  # noqa: E402
from solver_scip_json import verificar  # noqa: E402


def inst(d, T=10, O_max=3, c_f=10.0, c_o=1.0, nome="teste"):
    return {"nome": nome, "n": len(d), "duracoes": list(d), "duracao_bloco": T,
            "hora_extra_max": O_max, "custo_bloco": c_f, "custo_hora_extra": c_o}


def otimo_forca_bruta(instancia):
    """Enumera todas as particoes das ordens em equipes (n pequeno)."""
    d, T, O_max, c_f, c_o = H.parametros(instancia)
    n = len(d)
    melhor = None
    # strings de crescimento restrito: a ordem i vai para uma equipe <= max anterior + 1
    def rec(i, rotulos, k):
        nonlocal melhor
        if i == n:
            cargas = [0] * k
            for item, j in enumerate(rotulos):
                cargas[j] += d[item]
            if max(cargas) <= T + O_max:
                c = c_f * k + c_o * sum(max(0, L - T) for L in cargas)
                melhor = c if melhor is None else min(melhor, c)
            return
        for j in range(k + 1):
            rec(i + 1, rotulos + [j], max(k, j + 1))
    rec(0, [], 0)
    return melhor


def custo_independente(instancia, alocacao):
    d, T, O_max, c_f, c_o = H.parametros(instancia)
    cargas = [sum(d[i] for i in e) for e in alocacao]
    return c_f * len(alocacao) + c_o * sum(max(0, L - T) for L in cargas), max(cargas)


class TestInstanciasPequenas(unittest.TestCase):
    def test_otimo_conhecido_com_hora_extra(self):
        # {6,5} e {6}: 2 equipes e 1 min de hora extra -> 21.
        # {6,6} e {5} custaria 22; 3 equipes, 30; 1 equipe excede T + O_max.
        I = inst([6, 6, 5])
        self.assertEqual(otimo_forca_bruta(I), 21)
        r = H.resolver(I)
        self.assertEqual(r["custo"], 21)
        self.assertEqual((r["equipes"], r["hora_extra_total"]), (2, 1))
        # O LB nao e justo aqui (20 < 21), e a heuristica nao declara otimalidade.
        self.assertEqual(r["LB"], 20)
        self.assertFalse(r["otimo_provado_lb"])
        self.assertFalse(r["parada_antecipada"])

    def test_otimo_sem_hora_extra(self):
        I = inst([6, 4, 6, 4])
        r = H.resolver(I)
        self.assertEqual(r["custo"], 20)
        self.assertTrue(r["otimo_provado_lb"])
        self.assertTrue(r["parada_antecipada"])

    def test_busca_local_recupera_viabilidade(self):
        # LPT com k=2: {7,4} = 11 e {5,5,3} = 13 > T + O_max = 12.
        # Unica solucao viavel: {7,5} e {5,4,3}, ambas com 12.
        d, T, O_max = [7, 5, 5, 4, 3], 10, 2
        equipes, cargas = H.lpt(d, 2)
        self.assertGreater(max(cargas), T + O_max)
        info = H.busca_local(d, equipes, cargas, T, O_max, alvo=sum(d) - 2 * T)
        self.assertEqual(sorted(cargas), [12, 12])
        self.assertEqual(cargas, [sum(d[i] for i in e) for e in equipes])
        self.assertTrue(info["parada_antecipada"])

    def test_limitantes_e_viabilidade_contra_forca_bruta(self):
        rng = random.Random(0)
        for _ in range(300):
            n = rng.randint(1, 7)
            I = inst([rng.randint(1, 13) for _ in range(n)], T=10, O_max=3,
                     c_f=rng.choice([5.0, 8.0, 12.0]), c_o=1.0)
            opt = otimo_forca_bruta(I)
            r = H.resolver(I)
            self.assertLessEqual(r["LB"], r["LB_reforcado"] + 1e-9)
            self.assertLessEqual(r["LB_reforcado"], opt + 1e-9, I)
            self.assertGreaterEqual(r["custo"], opt - 1e-9)
            c, carga_max = custo_independente(I, r["alocacao"])
            self.assertAlmostEqual(c, r["custo"])
            self.assertLessEqual(carga_max, I["duracao_bloco"] + I["hora_extra_max"])
            if r["otimo_provado_lb_reforcado"]:
                self.assertAlmostEqual(r["custo"], opt)

    def test_deterministica(self):
        I = H.carregar_instancia(INSTANCIAS_BASE / "n150_s2.json")
        a, b = H.resolver(I), H.resolver(I)
        self.assertEqual(a["alocacao"], b["alocacao"])
        self.assertEqual(a["custo"], b["custo"])


class TestInstanciasDoProjeto(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with open(RESULTADOS / "gurobi.csv") as f:
            cls.gurobi = {(int(l["n"]), int(l["seed"])): l for l in csv.DictReader(f)}

    def test_18_instancias(self):
        arquivos = sorted(INSTANCIAS_BASE.glob("*.json"))
        self.assertEqual(len(arquivos), 18)
        for arq in arquivos:
            I = H.carregar_instancia(arq)
            r = H.resolver(I)
            # alocacao completa, viavel e com custo recalculado = custo informado
            custo, he = verificar(I, r["alocacao"])
            self.assertAlmostEqual(custo, r["custo"])
            self.assertEqual(he, r["hora_extra_total"])
            self.assertAlmostEqual(custo_independente(I, r["alocacao"])[0], r["custo"])
            g = self.gurobi[(I["n"], I["semente"])]
            # nenhuma solucao abaixo do limitante do Gurobi; LB nunca acima dele
            self.assertGreaterEqual(r["custo"], float(g["bound"]) - 1e-6, arq)
            self.assertLessEqual(r["LB_reforcado"], float(g["bound"]) + 1e-6, arq)

    def test_gerador_reproduz_instancias(self):
        from solver_scip import gerar_instancia
        for arq in INSTANCIAS_BASE.glob("*.json"):
            I = H.carregar_instancia(arq)
            self.assertEqual(gerar_instancia(I["n"], I["semente"]), I["duracoes"], arq)


if __name__ == "__main__":
    unittest.main()
