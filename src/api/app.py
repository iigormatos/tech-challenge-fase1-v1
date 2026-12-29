"""API FastAPI do sistema de apoio ao diagnóstico (Projeto 1 - Fase 2).

Endpoints:

- ``GET  /health``  — liveness/readiness.
- ``GET  /metrics`` — métricas Prometheus.
- ``POST /predict`` — predição + SHAP local.
- ``POST /explain`` — predição + SHAP + explicação clínica via LLM.

Documentação OpenAPI automática em ``/docs``. Os nomes dos campos JSON de
resposta e as rotas são **contratos externos** e permanecem inalterados; os
schemas aceitam payloads em pt-BR via ``AliasChoices``.
"""

from __future__ import annotations

import uuid
from typing import Any, Optional

import pandas as pd
from fastapi import FastAPI, HTTPException, Response
from fastapi.responses import JSONResponse
from pydantic import AliasChoices, BaseModel, ConfigDict, Field

from ..llm.evaluator import validar_fidelidade
from ..llm.explainer import ExplicadorClinico, obter_llm
from ..monitoring.observability import Cronometro, metricas, registrar_inferencia
from .service import ServicoModelo

app = FastAPI(
    title="Tech Challenge Fase 2 — Diagnóstico de Câncer de Mama",
    description=(
        "Serviço de apoio à triagem diagnóstica (Projeto 1): predição, "
        "interpretabilidade via SHAP e explicação clínica via LLM."
    ),
    version="2.0.0",
)

# Serviço carregado de forma preguiçosa (permite testes sem dados pesados).
_servico: Optional[ServicoModelo] = None


def obter_servico() -> ServicoModelo:
    global _servico
    if _servico is None:
        _servico = ServicoModelo()
    return _servico


# Alias de compatibilidade (usado pelos testes/consumidores antigos).
get_service = obter_servico


# --------------------------------------------------------------------------- #
# Schemas HTTP
# --------------------------------------------------------------------------- #
class RequisicaoPrevisao(BaseModel):
    model_config = ConfigDict(protected_namespaces=())

    features: dict[str, float] = Field(
        ..., description="Mapa feature -> valor (30 atributos biométricos traduzidos)."
    )
    case_id: Optional[str] = Field(default=None, description="Identificador do caso.")


class RequisicaoExplicacao(RequisicaoPrevisao):
    observacoes_clinicas: Optional[str] = Field(
        default=None,
        validation_alias=AliasChoices("observacoes_clinicas", "clinical_notes"),
        description="Notas clínicas em texto livre (Módulo 3). Alias retrocompatível: clinical_notes.",
    )
    prompt_strategy: str = Field(
        default="few_shot", description="Estratégia de prompt: 'zero_shot' ou 'few_shot'."
    )


class RespostaPrevisao(BaseModel):
    model_config = ConfigDict(protected_namespaces=())

    case_id: str
    model_name: str
    predicted_probability: float
    decision_threshold: float
    screening_alert: bool
    top_shap_features: list[dict[str, Any]]
    inference_latency_ms: float


class RespostaExplicacao(RespostaPrevisao):
    explanation_text: str
    prompt_strategy: str
    grounding_valid: bool
    llm_latency_ms: float
    provider: str
    llm_model: str


# --------------------------------------------------------------------------- #
# Endpoints
# --------------------------------------------------------------------------- #
@app.get("/health")
def verificar_saude() -> dict[str, str]:
    """Liveness/readiness probe."""
    return {"status": "ok"}


@app.get("/metrics")
def obter_metricas() -> Response:
    """Expõe métricas no formato Prometheus."""
    try:
        from prometheus_client import CONTENT_TYPE_LATEST, generate_latest

        return Response(content=generate_latest(), media_type=CONTENT_TYPE_LATEST)
    except Exception:
        return Response(
            content="# prometheus_client indisponível\n",
            media_type="text/plain",
        )


@app.post("/predict", response_model=RespostaPrevisao)
def prever_caso(req: RequisicaoPrevisao) -> RespostaPrevisao:
    """Predição + SHAP local."""
    request_id = str(uuid.uuid4())
    servico = obter_servico()
    try:
        X = pd.DataFrame([req.features])[servico.features]
    except KeyError as exc:
        metricas.registrar_requisicao("/predict", "422")
        raise HTTPException(status_code=422, detail=f"feature ausente: {exc}")

    with Cronometro() as cron:
        prob = float(servico.prever_proba(X)[0])
        contribs_shap = servico.contribuicoes_shap(X)[:5]

    alerta = bool(prob >= servico.limiar)
    metricas.registrar_requisicao("/predict", "200")
    metricas.registrar_latencia_inferencia("/predict", cron.latencia_ms)
    if alerta:
        metricas.registrar_alerta(servico.nome_modelo)

    registrar_inferencia(
        request_id=request_id, endpoint="/predict", model_name=servico.nome_modelo,
        inference_latency_ms=cron.latencia_ms,
    )

    return RespostaPrevisao(
        case_id=req.case_id or request_id,
        model_name=servico.nome_modelo,
        predicted_probability=prob,
        decision_threshold=servico.limiar,
        screening_alert=alerta,
        top_shap_features=contribs_shap,
        inference_latency_ms=round(cron.latencia_ms, 3),
    )


@app.post("/explain", response_model=RespostaExplicacao)
def explicar_caso(req: RequisicaoExplicacao) -> RespostaExplicacao:
    """Predição + SHAP + explicação clínica via LLM (com grounding)."""
    request_id = str(uuid.uuid4())
    servico = obter_servico()
    try:
        X = pd.DataFrame([req.features])[servico.features]
    except KeyError as exc:
        metricas.registrar_requisicao("/explain", "422")
        raise HTTPException(status_code=422, detail=f"feature ausente: {exc}")

    if req.prompt_strategy not in ("zero_shot", "few_shot"):
        metricas.registrar_requisicao("/explain", "422")
        raise HTTPException(status_code=422, detail="prompt_strategy inválido")

    with Cronometro() as cron_inf:
        requisicao = servico.montar_requisicao_explicacao(
            X, id_caso=req.case_id or request_id, observacoes_clinicas=req.observacoes_clinicas
        )

    with Cronometro() as cron_llm:
        explicador = ExplicadorClinico(obter_llm(), estrategia=req.prompt_strategy)
        laudo, saida = explicador.gerar_laudo(requisicao)

    valido, _problemas = validar_fidelidade(requisicao, laudo.texto_explicacao)

    # Usa a latência medida pelo provedor (saida.latencia_ms) quando disponível;
    # cai para o cronômetro externo caso contrário.
    latencia_llm_ms = getattr(saida, "latencia_ms", 0.0) or cron_llm.latencia_ms
    metricas.registrar_requisicao("/explain", "200")
    metricas.registrar_latencia_inferencia("/explain", cron_inf.latencia_ms)
    metricas.registrar_latencia_llm(saida.provedor, latencia_llm_ms)
    metricas.registrar_chamada_llm(saida.provedor)
    if requisicao.alerta_triagem:
        metricas.registrar_alerta(servico.nome_modelo)

    registrar_inferencia(
        request_id=request_id, endpoint="/explain", model_name=servico.nome_modelo,
        inference_latency_ms=cron_inf.latencia_ms, llm_latency_ms=latencia_llm_ms,
        prompt_tokens=saida.tokens_prompt, completion_tokens=saida.tokens_completacao,
        grounding_valid=valido,
    )

    return RespostaExplicacao(
        case_id=requisicao.id_caso,
        model_name=servico.nome_modelo,
        predicted_probability=requisicao.probabilidade_predita,
        decision_threshold=requisicao.limiar_decisao,
        screening_alert=requisicao.alerta_triagem,
        top_shap_features=[c.model_dump() for c in requisicao.fatores_shap],
        inference_latency_ms=round(cron_inf.latencia_ms, 3),
        explanation_text=laudo.texto_explicacao,
        prompt_strategy=req.prompt_strategy,
        grounding_valid=valido,
        llm_latency_ms=round(latencia_llm_ms, 3),
        provider=saida.provedor,
        llm_model=getattr(saida, "modelo", "desconhecido"),
    )


@app.get("/")
def raiz() -> JSONResponse:
    return JSONResponse({"service": "tech-challenge-fase2", "docs": "/docs"})
