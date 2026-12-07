"""Pastas do projeto, relativas à raiz do repositório (independem do diretório atual)."""

from pathlib import Path

RAIZ = Path(__file__).resolve().parent.parent

INSTANCIAS_BASE = RAIZ / "instancias" / "base"        # as 18 instâncias (n = 10 a 300)
INSTANCIAS_GRANDES = RAIZ / "instancias" / "grandes"  # n = 500, 1000, 2000
RESULTADOS = RAIZ / "resultados"                      # CSVs dos experimentos
FIGURAS = RESULTADOS / "figuras"                      # figuras do matplotlib
