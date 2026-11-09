"""
Geração e leitura das instâncias do problema

Cada instância é salva em JSON com todos os parâmetros do modelo, para 
reprodutibilidade dos resultados e para que as mesmas instâncias possam 
ser usadas pelas diferentes implementações de resolução.

Rodar:
    python instancias.py            # gera o conjunto padrão em ./instancias
"""

import json
import math
from pathlib import Path

import numpy as np

# Parâmetros padrão (minutos e unidades de custo normalizadas).
# Valores hipotéticos
PADRAO = {
    "duracao_bloco": 480,      # T: duração regular de um bloco (8 h)
    "hora_extra_max": 120,     # O_max: hora extra máxima por bloco (2 h)
    "tempo_limpeza": 30,       # tempo de limpeza/preparo somado a cada cirurgia
    "custo_bloco": 480.0,      # c_f: custo fixo de abrir um bloco
    "custo_hora_extra": 1.5,   # c_o: custo por minuto de hora extra
    "media_cirurgia": 120.0,   # média da duração da cirurgia (sem limpeza)
    "cv_cirurgia": 0.5,        # coeficiente de variação da duração
    "duracao_minima": 20,      # menor duração de cirurgia admitida
}

# Conjunto padrão: (nome, número de cirurgias, seed)
CONJUNTO_PADRAO = [
    ("P1", 10, 101), ("P2", 20, 102),
    ("M1", 40, 201), ("M2", 60, 202),
    ("G1", 100, 301), ("G2", 150, 302),
]


def gerar_instancia(nome, n, semente, **params):
    """Gera uma instância com n cirurgias de duração lognormal"""
    p = {**PADRAO, **params}
    rng = np.random.default_rng(semente)

    # Parametrização da lognormal a partir da média e do coeficiente de variação
    sigma2 = math.log(1 + p["cv_cirurgia"] ** 2)
    mu = math.log(p["media_cirurgia"]) - sigma2 / 2
    brutas = rng.lognormal(mean=mu, sigma=math.sqrt(sigma2), size=n)

    # Cada item precisa caber em um bloco estendido (d_i <= T + O_max)
    teto = p["duracao_bloco"] + p["hora_extra_max"] - p["tempo_limpeza"]
    cirurgias = np.clip(np.rint(brutas), p["duracao_minima"], teto).astype(int)
    duracoes = [int(c) + p["tempo_limpeza"] for c in cirurgias]

    return {
        "nome": nome,
        "semente": semente,
        "n": n,
        "duracoes": duracoes,  # d_i já inclui o tempo de limpeza
        "duracao_bloco": p["duracao_bloco"],
        "hora_extra_max": p["hora_extra_max"],
        "custo_bloco": p["custo_bloco"],
        "custo_hora_extra": p["custo_hora_extra"],
        "geracao": {k: p[k] for k in
                    ("media_cirurgia", "cv_cirurgia", "tempo_limpeza", "duracao_minima")},
    }


def salvar(instancia, pasta="instancias"):
    Path(pasta).mkdir(exist_ok=True)
    caminho = Path(pasta) / f"{instancia['nome']}.json"
    caminho.write_text(json.dumps(instancia, indent=2, ensure_ascii=False))
    return caminho


def carregar(caminho):
    return json.loads(Path(caminho).read_text())


if __name__ == "__main__":
    for nome, n, semente in CONJUNTO_PADRAO:
        inst = gerar_instancia(nome, n, semente)
        caminho = salvar(inst)
        total = sum(inst["duracoes"])
        print(f"{caminho}: n={n}, soma das durações={total} min")
