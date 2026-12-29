"""Representação de genes do Algoritmo Genético.

Cada hiperparâmetro de um modelo é representado por uma :class:`EspecificacaoGene`,
que declara o tipo (``float``/``int``/``categorical``), os limites ou escolhas
válidas e, opcionalmente, escala logarítmica. A partir da especificação criamos
um :class:`Gene` concreto que sabe amostrar, validar (``limitar``) e converter
entre o valor "real" (usado pelo estimador) e a representação interna.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from typing import Any, Sequence

TIPOS_GENE = ("float", "int", "categorical")


@dataclass(frozen=True)
class EspecificacaoGene:
    """Especificação imutável de um gene (um hiperparâmetro).

    Parâmetros
    ----------
    nome:
        Nome do hiperparâmetro, como aceito pelo estimador scikit-learn
        (ex.: ``"C"``, ``"n_estimators"``, ``"kernel"``).
    tipo_gene:
        ``"float"``, ``"int"`` ou ``"categorical"``.
    limites_ou_escolhas:
        Para ``float``/``int``: ``(minimo, maximo)`` inclusivos. Para
        ``categorical``: sequência de valores possíveis.
    escala_log:
        Se ``True`` (apenas float/int), a amostragem e a mutação ocorrem em
        escala logarítmica (útil para ``C`` e ``gamma``).
    """

    nome: str
    tipo_gene: str
    limites_ou_escolhas: Any
    escala_log: bool = False

    def __post_init__(self) -> None:
        if self.tipo_gene not in TIPOS_GENE:
            raise ValueError(
                f"tipo_gene inválido: {self.tipo_gene!r}. Use um de {TIPOS_GENE}."
            )
        if self.tipo_gene in ("float", "int"):
            if not (isinstance(self.limites_ou_escolhas, (tuple, list)) and len(self.limites_ou_escolhas) == 2):
                raise ValueError(
                    f"Gene '{self.nome}' ({self.tipo_gene}) exige limites (minimo, maximo)."
                )
            minimo, maximo = self.limites_ou_escolhas
            if minimo > maximo:
                raise ValueError(f"Gene '{self.nome}': minimo ({minimo}) > maximo ({maximo}).")
            if self.escala_log and minimo <= 0:
                raise ValueError(
                    f"Gene '{self.nome}': escala_log exige minimo > 0 (recebido {minimo})."
                )
        else:  # categorical
            if not self.limites_ou_escolhas:
                raise ValueError(f"Gene '{self.nome}' categorical sem escolhas.")
            if self.escala_log:
                raise ValueError(
                    f"Gene '{self.nome}': escala_log não se aplica a categorical."
                )


class Gene:
    """Gene concreto derivado de uma :class:`EspecificacaoGene`.

    Guarda o valor corrente e oferece operações de amostragem, validação e
    conversão. ``valor`` sempre retorna o valor "real" (ex.: ``n_estimators``
    como ``int``), nunca a representação interna.
    """

    def __init__(self, especificacao: EspecificacaoGene, valor: Any | None = None):
        self.especificacao = especificacao
        if valor is None:
            valor = self.amostrar()
        self.valor = self.limitar(valor)

    # ------------------------------------------------------------------ #
    # Amostragem
    # ------------------------------------------------------------------ #
    def amostrar(self, rng: random.Random | None = None) -> Any:
        rng = rng or random
        if self.especificacao.tipo_gene == "categorical":
            return rng.choice(list(self.especificacao.limites_ou_escolhas))

        minimo, maximo = self.especificacao.limites_ou_escolhas
        if self.especificacao.escala_log:
            log_min, log_max = math.log(minimo), math.log(maximo)
            bruto = math.exp(rng.uniform(log_min, log_max))
        else:
            bruto = rng.uniform(minimo, maximo)

        if self.especificacao.tipo_gene == "int":
            return int(round(bruto))
        return float(bruto)

    # ------------------------------------------------------------------ #
    # Validação / limites
    # ------------------------------------------------------------------ #
    def limitar(self, valor: Any) -> Any:
        """Aplica os limites/escolhas do gene, devolvendo um valor válido."""
        if self.especificacao.tipo_gene == "categorical":
            if valor not in self.especificacao.limites_ou_escolhas:
                # fallback determinístico para a primeira escolha válida
                return list(self.especificacao.limites_ou_escolhas)[0]
            return valor

        minimo, maximo = self.especificacao.limites_ou_escolhas
        valor = max(minimo, min(maximo, valor))
        if self.especificacao.tipo_gene == "int":
            return int(round(valor))
        return float(valor)

    def definir_valor(self, valor: Any) -> None:
        self.valor = self.limitar(valor)

    # ------------------------------------------------------------------ #
    # Utilidades
    # ------------------------------------------------------------------ #
    def copiar(self) -> "Gene":
        return Gene(self.especificacao, self.valor)

    def para_dict(self) -> dict[str, Any]:
        return {self.especificacao.nome: self.valor}

    def __repr__(self) -> str:  # pragma: no cover - conveniência de debug
        return f"Gene({self.especificacao.nome}={self.valor!r})"


def criar_espaco_busca(
    especificacoes: Sequence[EspecificacaoGene], rng: random.Random | None = None
) -> list[Gene]:
    """Cria uma lista de genes amostrados a partir das especificações."""
    genes: list[Gene] = []
    for especificacao in especificacoes:
        gene = Gene(especificacao)
        gene.definir_valor(gene.amostrar(rng))
        genes.append(gene)
    return genes


# --------------------------------------------------------------------------- #
# Espaços de busca por modelo (espelham o catálogo da Fase 1)
# --------------------------------------------------------------------------- #
def espacos_busca_por_modelo() -> dict[str, list[EspecificacaoGene]]:
    """Espaços de busca alinhados aos 4 modelos da Fase 1.

    Os limites cobrem (e extrapolam de forma conservadora) as grades do
    ``GridSearchCV`` da Fase 1, dando ao AG margem para explorar além.
    """
    return {
        "Regressão Logística": [
            # Grid Fase 1: C ∈ {0.01, 0.1, 1, 10}
            EspecificacaoGene("C", "float", (0.001, 100.0), escala_log=True),
        ],
        "Random Forest": [
            # Grid Fase 1: n_estimators ∈ {200, 400}, max_depth ∈ {None, 5, 10}
            EspecificacaoGene("n_estimators", "int", (100, 600)),
            EspecificacaoGene("max_depth", "int", (3, 30)),
            EspecificacaoGene("min_samples_split", "int", (2, 20)),
            EspecificacaoGene("min_samples_leaf", "int", (1, 10)),
            EspecificacaoGene("max_features", "categorical", ("sqrt", "log2", None)),
        ],
        "SVM (RBF)": [
            # Grid Fase 1: C ∈ {0.1, 1, 10}, gamma ∈ {scale, auto}
            EspecificacaoGene("C", "float", (0.01, 100.0), escala_log=True),
            EspecificacaoGene("gamma", "float", (1e-4, 10.0), escala_log=True),
        ],
        "KNN": [
            # Grid Fase 1: n_neighbors ∈ {3, 5, 7, 9, 11}
            EspecificacaoGene("n_neighbors", "int", (1, 25)),
            EspecificacaoGene("weights", "categorical", ("uniform", "distance")),
            EspecificacaoGene("p", "int", (1, 2)),  # 1 = Manhattan, 2 = Euclidiana
        ],
    }
