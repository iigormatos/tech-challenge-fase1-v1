"""Módulo de integração com LLMs para interpretação clínica de diagnósticos.

Camada que traduz saídas estatísticas (probabilidade, limiar, SHAP) em
explicações clínicas em linguagem natural para apoio à decisão médica.

Componentes:

- :mod:`src.llm.schemas`   — contratos Pydantic de entrada/saída (ponte p/ Módulo 3).
- :mod:`src.llm.prompts`   — prompts zero-shot e few-shot calibrados.
- :mod:`src.llm.explainer` — provedores de LLM (OpenAI/Gemini/Groq/Ollama) + Mock.
- :mod:`src.llm.evaluator` — avaliação comparativa + verificador de grounding.
"""

from __future__ import annotations

from .schemas import (
    ContribuicaoShap,
    DadosTriagemPaciente,
    LaudoInterpretativo,
)

__all__ = [
    "ContribuicaoShap",
    "DadosTriagemPaciente",
    "LaudoInterpretativo",
]
