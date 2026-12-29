"""Motor evolutivo do Algoritmo Genético e orquestração de experimentos.

Implementa o ciclo geracional (seleção por torneio + elitismo, cruzamento,
mutação) com registro por geração de ``melhor_aptidao``, ``aptidao_media``,
``desvio_aptidao`` e ``tempo_decorrido_s``. Também define as 3 configurações de
experimento obrigatórias.
"""

from __future__ import annotations

import random
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Sequence

import numpy as np

from .chromosome import EspecificacaoGene, Gene, criar_espaco_busca
from .fitness import AvaliadorAptidao
from .operators import (
    aplicar_mutacao,
    aplicar_mutacao_decrescente,
    cruzar,
    selecionar_elite,
    selecionar_por_torneio,
)


@dataclass
class ConfiguracaoAG:
    """Configuração de uma execução do AG."""

    nome: str = "experimento"
    tamanho_populacao: int = 24
    geracoes: int = 20
    taxa_cruzamento: float = 0.80
    taxa_mutacao: float = 0.10
    mutacao_final: float | None = None  # se definido, usa mutação decrescente
    tamanho_torneio: int = 3
    elitismo: int = 2
    alpha: float = 0.5  # BLX-alpha
    fracao_sigma: float = 0.2
    semente: int = 42

    def __post_init__(self) -> None:
        if self.tamanho_populacao < 2:
            raise ValueError("tamanho_populacao deve ser >= 2")
        if self.elitismo >= self.tamanho_populacao:
            raise ValueError("elitismo deve ser < tamanho_populacao")


@dataclass
class Individuo:
    """Indivíduo: cromossomo + aptidão + métricas detalhadas."""

    genes: list[Gene]
    aptidao: float = float("-inf")
    detalhes: dict[str, float] = field(default_factory=dict)

    def params(self) -> dict[str, Any]:
        return {g.especificacao.nome: g.valor for g in self.genes}

    def copiar(self) -> "Individuo":
        return Individuo(
            genes=[g.copiar() for g in self.genes],
            aptidao=self.aptidao,
            detalhes=dict(self.detalhes),
        )


@dataclass
class RegistroGeracao:
    geracao: int
    melhor_aptidao: float
    aptidao_media: float
    desvio_aptidao: float
    tempo_decorrido_s: float
    melhores_params: dict[str, Any]
    taxa_mutacao: float


class OtimizadorGenetico:
    """Otimizador genético para um único modelo/hiperparâmetros.

    Parâmetros
    ----------
    especificacoes:
        Lista de :class:`EspecificacaoGene` que definem o espaço de busca.
    avaliador:
        :class:`AvaliadorAptidao` já construído sobre ``(X_treino, y_treino)``.
    configuracao:
        :class:`ConfiguracaoAG` com a configuração evolutiva.
    """

    def __init__(
        self,
        especificacoes: Sequence[EspecificacaoGene],
        avaliador: AvaliadorAptidao,
        configuracao: ConfiguracaoAG,
    ):
        self.especificacoes = list(especificacoes)
        self.avaliador = avaliador
        self.configuracao = configuracao
        self.rng = random.Random(configuracao.semente)
        self.historico: list[RegistroGeracao] = []
        self.melhor_individuo: Individuo | None = None

    # ------------------------------------------------------------------ #
    def _criar_populacao_inicial(self) -> list[Individuo]:
        populacao: list[Individuo] = []
        for _ in range(self.configuracao.tamanho_populacao):
            genes = criar_espaco_busca(self.especificacoes, self.rng)
            populacao.append(Individuo(genes=genes))
        return populacao

    def _avaliar(self, individuo: Individuo) -> Individuo:
        resultado = self.avaliador.avaliar(individuo.params())
        individuo.aptidao = resultado.aptidao
        individuo.detalhes = resultado.para_dict()
        return individuo

    def _taxa_mutacao_corrente(self, geracao: int) -> float:
        cfg = self.configuracao
        if cfg.mutacao_final is None:
            return cfg.taxa_mutacao
        if cfg.geracoes <= 1:
            return cfg.mutacao_final
        fracao = geracao / (cfg.geracoes - 1)
        return cfg.taxa_mutacao + (cfg.mutacao_final - cfg.taxa_mutacao) * fracao

    # ------------------------------------------------------------------ #
    def executar(self) -> Individuo:
        """Executa a evolução e retorna o melhor indivíduo."""
        t0 = time.perf_counter()
        populacao = [self._avaliar(ind) for ind in self._criar_populacao_inicial()]

        for geracao in range(self.configuracao.geracoes):
            aptidoes = np.array([ind.aptidao for ind in populacao])

            self.historico.append(
                RegistroGeracao(
                    geracao=geracao,
                    melhor_aptidao=float(aptidoes.max()),
                    aptidao_media=float(aptidoes.mean()),
                    desvio_aptidao=float(aptidoes.std()),
                    tempo_decorrido_s=time.perf_counter() - t0,
                    melhores_params=max(populacao, key=lambda i: i.aptidao).params(),
                    taxa_mutacao=self._taxa_mutacao_corrente(geracao),
                )
            )

            if geracao == self.configuracao.geracoes - 1:
                break  # última geração: só registra, não reproduz

            # --- seleção + elitismo ---
            ranqueados = [(ind.genes, ind.aptidao) for ind in populacao]
            nova_geracao: list[Individuo] = [
                Individuo(genes=genes)
                for genes in selecionar_elite(ranqueados, self.configuracao.elitismo)
            ]

            # --- reprodução até completar a população ---
            while len(nova_geracao) < self.configuracao.tamanho_populacao:
                pai_a = selecionar_por_torneio(ranqueados, self.configuracao.tamanho_torneio, self.rng)
                pai_b = selecionar_por_torneio(ranqueados, self.configuracao.tamanho_torneio, self.rng)
                filho_a, filho_b = cruzar(
                    pai_a, pai_b, self.configuracao.taxa_cruzamento, self.configuracao.alpha, self.rng
                )
                taxa = self._taxa_mutacao_corrente(geracao)
                if self.configuracao.mutacao_final is not None:
                    filho_a = aplicar_mutacao_decrescente(
                        filho_a, geracao, self.configuracao.geracoes,
                        self.configuracao.taxa_mutacao, self.configuracao.mutacao_final,
                        self.configuracao.fracao_sigma, self.rng,
                    )
                    filho_b = aplicar_mutacao_decrescente(
                        filho_b, geracao, self.configuracao.geracoes,
                        self.configuracao.taxa_mutacao, self.configuracao.mutacao_final,
                        self.configuracao.fracao_sigma, self.rng,
                    )
                else:
                    filho_a = aplicar_mutacao(filho_a, taxa, self.configuracao.fracao_sigma, self.rng)
                    filho_b = aplicar_mutacao(filho_b, taxa, self.configuracao.fracao_sigma, self.rng)

                nova_geracao.append(self._avaliar(Individuo(genes=filho_a)))
                if len(nova_geracao) < self.configuracao.tamanho_populacao:
                    nova_geracao.append(self._avaliar(Individuo(genes=filho_b)))

            populacao = nova_geracao

        self.melhor_individuo = max(populacao, key=lambda i: i.aptidao)
        return self.melhor_individuo

    # ------------------------------------------------------------------ #
    def historico_como_registros(self) -> list[dict[str, Any]]:
        """Histórico serializado no formato do CSV/artefato (chaves em inglês)."""
        return [
            {
                "generation": r.geracao,
                "best_fitness": r.melhor_aptidao,
                "mean_fitness": r.aptidao_media,
                "std_fitness": r.desvio_aptidao,
                "elapsed_sec": r.tempo_decorrido_s,
                "mutation_rate": r.taxa_mutacao,
                "best_params": r.melhores_params,
            }
            for r in self.historico
        ]


# --------------------------------------------------------------------------- #
# Experimentos obrigatórios
# --------------------------------------------------------------------------- #
def experimentos_padrao() -> list[ConfiguracaoAG]:
    """As 3 configurações de experimento exigidas pela especificação.

    Os nomes são mantidos idênticos aos já gravados em ``reports/ag_historico.csv``
    e ``models/ag_best_params.json`` para preservar a rastreabilidade dos artefatos.
    """
    return [
        ConfiguracaoAG(
            nome="Exp 1 (Exploração Rápida)",
            tamanho_populacao=12, geracoes=10, taxa_cruzamento=0.75,
            taxa_mutacao=0.15, tamanho_torneio=2, elitismo=1, semente=42,
        ),
        ConfiguracaoAG(
            nome="Exp 2 (Balanceado)",
            tamanho_populacao=24, geracoes=20, taxa_cruzamento=0.80,
            taxa_mutacao=0.10, tamanho_torneio=3, elitismo=2, semente=42,
        ),
        ConfiguracaoAG(
            nome="Exp 3 (Alta Diversidade / Mutação Decrescente)",
            tamanho_populacao=40, geracoes=25, taxa_cruzamento=0.85,
            taxa_mutacao=0.25, mutacao_final=0.05, tamanho_torneio=3, elitismo=2,
            semente=42,
        ),
    ]


def executar_experimentos(
    especificacoes: Sequence[EspecificacaoGene],
    fabrica_avaliador: Callable[[], AvaliadorAptidao],
    experimentos: Sequence[ConfiguracaoAG] | None = None,
) -> dict[str, dict[str, Any]]:
    """Executa os experimentos e devolve histórico + melhor indivíduo por experimento.

    ``fabrica_avaliador`` cria um novo :class:`AvaliadorAptidao` por experimento
    (cache isolado, sem reaproveitar avaliações entre execuções).
    """
    experimentos = experimentos or experimentos_padrao()
    saida: dict[str, dict[str, Any]] = {}
    for cfg in experimentos:
        avaliador = fabrica_avaliador()
        otimizador = OtimizadorGenetico(especificacoes, avaliador, cfg)
        melhor = otimizador.executar()
        saida[cfg.nome] = {
            "config": cfg,
            "history": otimizador.historico_como_registros(),
            "best_params": melhor.params(),
            "best_fitness": melhor.aptidao,
            "best_details": melhor.detalhes,
        }
    return saida
