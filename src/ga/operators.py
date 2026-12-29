"""Operadores genéticos: seleção, cruzamento e mutação.

Implementação explícita, agnóstica ao domínio:

- Seleção por torneio (``selecionar_por_torneio``) + elitismo (``selecionar_elite``).
- Cruzamento uniforme com BLX-alpha para genes contínuos/inteiros e troca
  uniforme de alelos para categóricos (``cruzar``).
- Mutação gaussiana (ou log-gaussiana) para float, incremento/decremento
  inteiro para int e reamostragem para categorical (``aplicar_mutacao``), sempre
  com ``limitar`` às fronteiras válidas.
"""

from __future__ import annotations

import math
import random
from typing import List, Sequence, Tuple

from .chromosome import Gene

Cromossomo = List[Gene]


# --------------------------------------------------------------------------- #
# Seleção
# --------------------------------------------------------------------------- #
def selecionar_por_torneio(
    populacao: Sequence[Tuple[Cromossomo, float]],
    tamanho_torneio: int = 3,
    rng: random.Random | None = None,
) -> Cromossomo:
    """Seleciona o melhor indivíduo de um torneio de tamanho ``tamanho_torneio``.

    ``populacao`` é uma sequência de ``(cromossomo, aptidao)``. Vence o de maior
    aptidão. O tamanho é truncado ao tamanho da população.
    """
    rng = rng or random
    if not populacao:
        raise ValueError("população vazia na seleção por torneio")
    tamanho_torneio = max(1, min(tamanho_torneio, len(populacao)))
    competidores = rng.sample(list(populacao), tamanho_torneio)
    vencedor = max(competidores, key=lambda ind: ind[1])
    return vencedor[0]


def selecionar_elite(
    populacao: Sequence[Tuple[Cromossomo, float]],
    quantidade_elite: int,
) -> List[Cromossomo]:
    """Retorna os ``quantidade_elite`` melhores indivíduos (cópias) para elitismo."""
    if quantidade_elite <= 0:
        return []
    ordenados = sorted(populacao, key=lambda ind: ind[1], reverse=True)
    return [[g.copiar() for g in crom] for crom, _ in ordenados[:quantidade_elite]]


# --------------------------------------------------------------------------- #
# Cruzamento
# --------------------------------------------------------------------------- #
def _blx_alpha(a: float, b: float, alpha: float, rng: random.Random) -> float:
    """BLX-alpha: amostra em ``[min - alpha*range, max + alpha*range]``."""
    if a > b:
        a, b = b, a
    diff = b - a
    minimo = a - alpha * diff
    maximo = b + alpha * diff
    return rng.uniform(minimo, maximo)


def cruzar(
    pai_a: Cromossomo,
    pai_b: Cromossomo,
    taxa_cruzamento: float = 0.8,
    alpha: float = 0.5,
    rng: random.Random | None = None,
) -> Tuple[Cromossomo, Cromossomo]:
    """Cruzamento uniforme com BLX-alpha (float/int) e troca de alelos (categorical).

    Cada gene é trocado com probabilidade ``taxa_cruzamento``. Para genes
    contínuos/inteiros, aplica BLX-alpha entre os valores dos dois pais; para
    categóricos, simplesmente troca os alelos. O resultado é sempre validado
    com ``limitar``.
    """
    rng = rng or random
    if len(pai_a) != len(pai_b):
        raise ValueError("pais com tamanhos de cromossomo diferentes")

    filho_a: Cromossomo = []
    filho_b: Cromossomo = []
    for gene_a, gene_b in zip(pai_a, pai_b):
        especificacao = gene_a.especificacao
        if rng.random() < taxa_cruzamento:
            if especificacao.tipo_gene == "categorical":
                valor_a, valor_b = gene_b.valor, gene_a.valor  # troca de alelos
            else:
                valor_a = gene_a.limitar(_blx_alpha(float(gene_a.valor), float(gene_b.valor), alpha, rng))
                valor_b = gene_b.limitar(_blx_alpha(float(gene_a.valor), float(gene_b.valor), alpha, rng))
        else:
            valor_a, valor_b = gene_a.valor, gene_b.valor

        novo_a = gene_a.copiar()
        novo_a.definir_valor(valor_a)
        novo_b = gene_b.copiar()
        novo_b.definir_valor(valor_b)
        filho_a.append(novo_a)
        filho_b.append(novo_b)

    return filho_a, filho_b


# --------------------------------------------------------------------------- #
# Mutação
# --------------------------------------------------------------------------- #
def aplicar_mutacao(
    cromossomo: Cromossomo,
    taxa_mutacao: float = 0.1,
    fracao_sigma: float = 0.2,
    rng: random.Random | None = None,
) -> Cromossomo:
    """Muta cada gene com probabilidade ``taxa_mutacao`` (in-place em cópia).

    - ``float``: perturbação gaussiana ``N(0, fracao_sigma * amplitude)``; se
      ``escala_log``, a perturbação é multiplicativa em escala log.
    - ``int``: incremento/decremento de ±1.
    - ``categorical``: reamostragem uniforme das escolhas.
    Tudo passa por ``limitar`` para respeitar as fronteiras.
    """
    rng = rng or random
    mutado: Cromossomo = []
    for gene in cromossomo:
        novo = gene.copiar()
        especificacao = novo.especificacao
        if rng.random() < taxa_mutacao:
            if especificacao.tipo_gene == "categorical":
                novo.definir_valor(rng.choice(list(especificacao.limites_ou_escolhas)))
            elif especificacao.tipo_gene == "int":
                passo = rng.choice((-1, 1))
                novo.definir_valor(int(novo.valor) + passo)
            else:  # float
                minimo, maximo = especificacao.limites_ou_escolhas
                if especificacao.escala_log:
                    log_val = _log_seguro(novo.valor)
                    sigma = fracao_sigma * (_log_seguro(maximo) - _log_seguro(minimo))
                    log_val += rng.gauss(0.0, sigma)
                    novo.definir_valor(_exp_seguro(log_val))
                else:
                    sigma = fracao_sigma * (maximo - minimo)
                    novo.definir_valor(float(novo.valor) + rng.gauss(0.0, sigma))
        mutado.append(novo)
    return mutado


def aplicar_mutacao_decrescente(
    cromossomo: Cromossomo,
    geracao: int,
    total_geracoes: int,
    mutacao_inicial: float = 0.25,
    mutacao_final: float = 0.05,
    fracao_sigma: float = 0.2,
    rng: random.Random | None = None,
) -> Cromossomo:
    """Mutação com taxa decrescente (Exp 3): ``inicial -> final`` linearmente.

    Permite alta diversidade no início (exploração) e refinamento ao final
    (explotação).
    """
    if total_geracoes <= 1:
        taxa = mutacao_final
    else:
        fracao = geracao / (total_geracoes - 1)
        taxa = mutacao_inicial + (mutacao_final - mutacao_inicial) * fracao
    return aplicar_mutacao(cromossomo, taxa_mutacao=taxa, fracao_sigma=fracao_sigma, rng=rng)


def _log_seguro(x: float) -> float:
    return math.log(max(x, 1e-12))


def _exp_seguro(x: float) -> float:
    return math.exp(max(min(x, 700.0), -700.0))
