"""Monitoramento, logging estruturado e métricas Prometheus.

Expõe:

- :func:`configurar_logging_json` — logging em JSON com os campos exigidos.
- :func:`registrar_inferencia` — registra uma linha JSON por requisição.
- :class:`Metricas` — contadores/histogramas Prometheus (requisições, alertas,
  latência de inferência ML e de geração LLM).

Observação: os nomes das métricas Prometheus (``tc2_*``) e as chaves do log JSON
(``request_id``, ``endpoint``, ``model_name``, ``inference_latency_ms`` etc.) são
**contratos externos** e permanecem inalterados.
"""

from __future__ import annotations

import json
import logging
import sys
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Optional

# --------------------------------------------------------------------------- #
# Logging estruturado em JSON
# --------------------------------------------------------------------------- #
_CAMPOS_FORMATO_LOG = (
    "request_id", "timestamp", "endpoint", "model_name",
    "inference_latency_ms", "llm_latency_ms",
    "prompt_tokens", "completion_tokens", "grounding_valid",
)


class _FormatadorJson(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }
        extra = getattr(record, "extra_fields", None)
        if isinstance(extra, dict):
            payload.update(extra)
        return json.dumps(payload, ensure_ascii=False)


def configurar_logging_json(
    nivel: int = logging.INFO, nome_logger: str = "observability"
) -> logging.Logger:
    """Configura (idempotente) um logger com saída JSON em stdout."""
    logger = logging.getLogger(nome_logger)
    logger.setLevel(nivel)
    if not any(isinstance(h.formatter, _FormatadorJson) for h in logger.handlers):
        handler = logging.StreamHandler(sys.stdout)
        handler.setFormatter(_FormatadorJson())
        logger.addHandler(handler)
    logger.propagate = False
    return logger


_logger = configurar_logging_json()


def registrar_inferencia(
    request_id: str,
    endpoint: str,
    model_name: str,
    inference_latency_ms: float,
    llm_latency_ms: Optional[float] = None,
    prompt_tokens: int = 0,
    completion_tokens: int = 0,
    grounding_valid: Optional[bool] = None,
    logger: Optional[logging.Logger] = None,
) -> dict[str, Any]:
    """Emite uma linha de log JSON com os campos de observabilidade exigidos."""
    registro = {
        "request_id": request_id,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "endpoint": endpoint,
        "model_name": model_name,
        "inference_latency_ms": round(float(inference_latency_ms), 3),
        "llm_latency_ms": round(float(llm_latency_ms), 3) if llm_latency_ms is not None else None,
        "prompt_tokens": int(prompt_tokens),
        "completion_tokens": int(completion_tokens),
        "grounding_valid": grounding_valid,
    }
    (logger or _logger).info("inference", extra={"extra_fields": registro})
    return registro


# --------------------------------------------------------------------------- #
# Métricas Prometheus
# --------------------------------------------------------------------------- #
try:  # pragma: no cover - import opcional
    from prometheus_client import Counter, Histogram, REGISTRY

    _PROM_DISPONIVEL = True
except Exception:  # pragma: no cover
    _PROM_DISPONIVEL = False


@dataclass
class Metricas:
    """Coleção de métricas Prometheus do serviço.

    Encapsula contadores e histogramas; se ``prometheus_client`` não estiver
    instalado, cai para um backend em memória (útil em ambientes mínimos/testes).
    """

    _contadores: dict[str, Any] = field(default_factory=dict)
    _histogramas: dict[str, Any] = field(default_factory=dict)
    _fallback: dict[str, Any] = field(default_factory=dict)
    habilitado: bool = _PROM_DISPONIVEL

    def __post_init__(self) -> None:
        if not self.habilitado:
            return
        # Contadores
        self._contadores["requests"] = _contador_seguro(
            "tc2_requests_total", "Total de requisições por endpoint/status",
            ("endpoint", "status"),
        )
        self._contadores["alerts"] = _contador_seguro(
            "tc2_screening_alerts_total", "Total de alertas de triagem emitidos",
            ("model_name",),
        )
        self._contadores["llm_calls"] = _contador_seguro(
            "tc2_llm_calls_total", "Total de chamadas à LLM por provedor",
            ("provider",),
        )
        # Histogramas
        self._histogramas["inference"] = _histograma_seguro(
            "tc2_inference_latency_ms", "Latência de inferência ML (ms)",
            ("endpoint",),
        )
        self._histogramas["llm"] = _histograma_seguro(
            "tc2_llm_latency_ms", "Latência de geração LLM (ms)",
            ("provider",),
        )

    # ------------------------------------------------------------------ #
    def registrar_requisicao(self, endpoint: str, status: str) -> None:
        self._incrementar("requests", endpoint=endpoint, status=status)

    def registrar_alerta(self, model_name: str) -> None:
        self._incrementar("alerts", model_name=model_name)

    def registrar_chamada_llm(self, provider: str) -> None:
        self._incrementar("llm_calls", provider=provider)

    def registrar_latencia_inferencia(self, endpoint: str, ms: float) -> None:
        self._observar("inference", ms, endpoint=endpoint)

    def registrar_latencia_llm(self, provider: str, ms: float) -> None:
        self._observar("llm", ms, provider=provider)

    # ------------------------------------------------------------------ #
    def _incrementar(self, nome: str, **rotulos) -> None:
        if self.habilitado and nome in self._contadores:
            try:
                self._contadores[nome].labels(**rotulos).inc()
                return
            except Exception:
                pass
        chave = f"{nome}:{sorted(rotulos.items())}"
        self._fallback[chave] = self._fallback.get(chave, 0) + 1

    def _observar(self, nome: str, valor: float, **rotulos) -> None:
        if self.habilitado and nome in self._histogramas:
            try:
                self._histogramas[nome].labels(**rotulos).observe(valor)
                return
            except Exception:
                pass
        self._fallback.setdefault(f"{nome}:{sorted(rotulos.items())}", []).append(valor)

    def snapshot(self) -> dict[str, Any]:
        """Retorna um snapshot do backend de fallback (para testes)."""
        return dict(self._fallback)


def _contador_seguro(nome: str, doc: str, rotulos: tuple[str, ...]):
    try:
        return Counter(nome, doc, rotulos)
    except ValueError:
        # Já registrado (ex.: reimport em testes) — reutiliza do registry.
        return REGISTRY._names_to_collectors.get(nome)  # type: ignore[attr-defined]


def _histograma_seguro(nome: str, doc: str, rotulos: tuple[str, ...]):
    try:
        return Histogram(nome, doc, rotulos)
    except ValueError:
        return REGISTRY._names_to_collectors.get(nome)  # type: ignore[attr-defined]


# Instância compartilhada pelo serviço.
metricas = Metricas()


class Cronometro:
    """Context manager para medir latência em milissegundos."""

    def __init__(self):
        self.latencia_ms: float = 0.0
        self._t0: float = 0.0

    def __enter__(self) -> "Cronometro":
        self._t0 = time.perf_counter()
        return self

    def __exit__(self, *exc) -> None:
        self.latencia_ms = (time.perf_counter() - self._t0) * 1000.0
