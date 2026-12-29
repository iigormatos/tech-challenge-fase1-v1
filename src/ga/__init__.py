"""Algoritmo Genético para otimização de hiperparâmetros (Projeto 1 - Fase 2).

Componentes evolutivos implementados explicitamente (sem AutoML caixa-preta):

- :mod:`src.ga.chromosome`  — representação de genes (float/int/categorical) e espaços de busca.
- :mod:`src.ga.operators`   — seleção por torneio + elitismo, cruzamento e mutação.
- :mod:`src.ga.fitness`     — função de aptidão clínica com CV out-of-fold (sem vazamento).
- :mod:`src.ga.optimizer`   — motor evolutivo, registro por geração e experimentos.
"""

from __future__ import annotations

from .chromosome import EspecificacaoGene, Gene, criar_espaco_busca, espacos_busca_por_modelo
from .fitness import AvaliadorAptidao, calcular_aptidao
from .model_factory import construir_pipeline, fabrica_pipeline
from .optimizer import (
    ConfiguracaoAG,
    Individuo,
    OtimizadorGenetico,
    executar_experimentos,
    experimentos_padrao,
)
from .operators import (
    aplicar_mutacao,
    aplicar_mutacao_decrescente,
    cruzar,
    selecionar_elite,
    selecionar_por_torneio,
)

__all__ = [
    "EspecificacaoGene",
    "Gene",
    "criar_espaco_busca",
    "espacos_busca_por_modelo",
    "construir_pipeline",
    "fabrica_pipeline",
    "selecionar_por_torneio",
    "selecionar_elite",
    "cruzar",
    "aplicar_mutacao",
    "aplicar_mutacao_decrescente",
    "AvaliadorAptidao",
    "calcular_aptidao",
    "ConfiguracaoAG",
    "OtimizadorGenetico",
    "Individuo",
    "experimentos_padrao",
    "executar_experimentos",
]
