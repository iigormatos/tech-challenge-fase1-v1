"""Testes de contrato HTTP dos endpoints /health, /metrics, /predict e /explain."""

from __future__ import annotations

import os

import pytest
from fastapi.testclient import TestClient

# Garante o mock de LLM nos testes (sem chave externa).
os.environ.setdefault("LLM_PROVIDER", "mock")


@pytest.fixture(scope="module")
def client(dados_split):
    """TestClient com o serviço real (fallback RF) e features de um caso real."""
    from src.api import app as app_mod

    # Reset do serviço para garantir inicialização limpa.
    app_mod._servico = None
    client = TestClient(app_mod.app)
    # força inicialização do serviço uma vez
    client.get("/health")
    app_mod.obter_servico()
    return client


@pytest.fixture(scope="module")
def features_exemplo(dados_split):
    df = dados_split["df"]
    return df.drop(columns=["diagnostico"]).iloc[0].to_dict()


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json() == {"status": "ok"}


def test_metrics(client):
    r = client.get("/metrics")
    assert r.status_code == 200
    # prometheus_client presente -> contém HELP/TYPE; senão, texto de fallback
    assert ("tc2_" in r.text) or ("prometheus_client indisponível" in r.text)


def test_predict_contrato(client, features_exemplo):
    r = client.post("/predict", json={"features": features_exemplo})
    assert r.status_code == 200
    body = r.json()
    for chave in (
        "case_id", "model_name", "predicted_probability", "decision_threshold",
        "screening_alert", "top_shap_features", "inference_latency_ms",
    ):
        assert chave in body
    assert 0.0 <= body["predicted_probability"] <= 1.0
    assert isinstance(body["screening_alert"], bool)
    assert len(body["top_shap_features"]) > 0
    feat = body["top_shap_features"][0]
    for chave in ("nome_atributo", "valor_paciente", "mediana_benigno",
                  "mediana_maligno", "valor_shap", "direcao"):
        assert chave in feat


def test_predict_feature_ausente_retorna_422(client):
    r = client.post("/predict", json={"features": {"apenas_uma": 1.0}})
    assert r.status_code == 422


def test_explain_contrato(client, features_exemplo):
    r = client.post("/explain", json={"features": features_exemplo, "prompt_strategy": "few_shot"})
    assert r.status_code == 200
    body = r.json()
    for chave in (
        "explanation_text", "prompt_strategy", "grounding_valid",
        "llm_latency_ms", "provider",
    ):
        assert chave in body
    assert body["prompt_strategy"] == "few_shot"
    assert body["provider"] == "mock"
    assert isinstance(body["grounding_valid"], bool)
    assert len(body["explanation_text"]) > 0


def test_explain_zero_shot(client, features_exemplo):
    r = client.post("/explain", json={"features": features_exemplo, "prompt_strategy": "zero_shot"})
    assert r.status_code == 200
    assert r.json()["prompt_strategy"] == "zero_shot"


def test_explain_strategy_invalida_retorna_422(client, features_exemplo):
    r = client.post("/explain", json={"features": features_exemplo, "prompt_strategy": "magica"})
    assert r.status_code == 422


def test_explain_com_observacoes_clinicas(client, features_exemplo):
    r = client.post("/explain", json={
        "features": features_exemplo,
        "prompt_strategy": "few_shot",
        "observacoes_clinicas": "Histórico familiar de câncer de mama.",
    })
    assert r.status_code == 200
    assert r.json()["grounding_valid"] is True


def test_explain_com_alias_clinical_notes(client, features_exemplo):
    """Retrocompatibilidade: payload com 'clinical_notes' continua aceito."""
    r = client.post("/explain", json={
        "features": features_exemplo,
        "prompt_strategy": "few_shot",
        "clinical_notes": "Nota legada via alias.",
    })
    assert r.status_code == 200
    assert r.json()["grounding_valid"] is True
