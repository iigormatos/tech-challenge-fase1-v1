"""Monitoramento e observabilidade do serviço de diagnóstico."""

from __future__ import annotations

from .observability import (
    Cronometro,
    Metricas,
    configurar_logging_json,
    metricas,
    registrar_inferencia,
)

__all__ = ["Metricas", "Cronometro", "configurar_logging_json", "registrar_inferencia", "metricas"]
