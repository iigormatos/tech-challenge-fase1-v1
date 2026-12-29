"""Testes de prompt, hook observacoes_clinicas e validador de grounding (Mock LLM)."""

from __future__ import annotations

import pytest

from src.llm.evaluator import validar_fidelidade
from src.llm.explainer import ExplicadorClinico, LlmSimulada
from src.llm.prompts import montar_prompt, montar_prompt_few_shot, montar_prompt_zero_shot


def test_prompt_zero_shot_contem_dados_do_caso(caso_exemplo):
    sistema, usuario = montar_prompt_zero_shot(caso_exemplo)
    assert "probabilidade de malignidade" in usuario
    assert "raio_pior" in usuario
    assert "limiar de decisão" in usuario
    # zero-shot não deve conter exemplos
    assert "EXEMPLO 1" not in sistema


def test_prompt_few_shot_tem_diretrizes_e_dois_exemplos(caso_exemplo):
    sistema, usuario = montar_prompt_few_shot(caso_exemplo)
    assert "EXEMPLO 1" in sistema and "EXEMPLO 2" in sistema
    # diretrizes médicas obrigatórias
    assert "NUNCA afirme um diagnóstico histopatológico definitivo" in sistema
    assert "não substitui o médico" in sistema
    # estrutura de resposta em 4 seções
    for secao in ("Síntese da Triagem", "Fatores Biométricos Determinantes",
                  "Confiabilidade Estatística", "Conduta Clínica Sugerida"):
        assert secao in sistema


def test_montar_prompt_seleciona_estrategia(caso_exemplo):
    s_zero, _ = montar_prompt(caso_exemplo, "zero_shot")
    s_few, _ = montar_prompt(caso_exemplo, "few_shot")
    assert s_zero != s_few
    with pytest.raises(ValueError):
        montar_prompt(caso_exemplo, "invalida")


def test_hook_observacoes_clinicas_aparece_no_prompt(caso_exemplo):
    _, usuario = montar_prompt_few_shot(caso_exemplo)
    assert "notas clínicas" in usuario.lower()
    assert caso_exemplo.observacoes_clinicas in usuario


def test_hook_observacoes_clinicas_opcional(caso_exemplo):
    req = caso_exemplo.model_copy(update={"observacoes_clinicas": None})
    _, usuario = montar_prompt_few_shot(req)
    assert "notas clínicas" not in usuario.lower()


def test_hook_aceita_alias_clinical_notes(caso_exemplo):
    """Retrocompatibilidade: payload antigo com 'clinical_notes' é aceito."""
    dados = caso_exemplo.model_dump(by_alias=False)
    dados.pop("observacoes_clinicas")
    dados["clinical_notes"] = "Nota legada via alias."
    from src.llm.schemas import DadosTriagemPaciente

    req = DadosTriagemPaciente(**dados)
    assert req.observacoes_clinicas == "Nota legada via alias."


def test_llm_simulada_e_deterministica(caso_exemplo):
    sistema, usuario = montar_prompt_few_shot(caso_exemplo)
    a = LlmSimulada(semente=1).generate(sistema, usuario)
    b = LlmSimulada(semente=1).generate(sistema, usuario)
    assert a.text == b.text
    assert a.provedor == "mock"


def test_grounding_valido_para_mock(caso_exemplo):
    explicador = ExplicadorClinico(LlmSimulada(), estrategia="few_shot")
    laudo, saida = explicador.gerar_laudo(caso_exemplo)
    valido, problemas = validar_fidelidade(caso_exemplo, laudo.texto_explicacao)
    assert valido, f"grounding falhou: {problemas}"


def test_grounding_detecta_probabilidade_divergente(caso_exemplo):
    texto_errado = (
        "Síntese da Triagem: probabilidade de malignidade de 12.0% "
        "(limiar 35.0%). raio_pior, pontos_concavos_pior. IC 90.0%-99.0%."
    )
    valido, problemas = validar_fidelidade(caso_exemplo, texto_errado)
    assert not valido
    assert any("probabilidade" in p for p in problemas)


def test_grounding_detecta_features_ausentes(caso_exemplo):
    texto_sem_features = (
        "Probabilidade 94.0%, limiar 35.0%, recall IC 90.0%-99.0%."
    )
    valido, problemas = validar_fidelidade(caso_exemplo, texto_sem_features)
    assert not valido
    assert any("SHAP" in p for p in problemas)


def test_grounding_detecta_ic_ausente(caso_exemplo):
    texto_sem_ic = (
        "Probabilidade 94.0%, limiar 35.0%. raio_pior e pontos_concavos_pior."
    )
    valido, problemas = validar_fidelidade(caso_exemplo, texto_sem_ic)
    assert not valido
    assert any("IC de Wilson" in p for p in problemas)


# --------------------------------------------------------------------------- #
# Fase 2 (incremental): provedores OpenAI-compatible, mock tipado e intervalo
# --------------------------------------------------------------------------- #
def test_saida_mock_tipada_interpola_dados_reais(caso_exemplo):
    """O mock interpola os dados reais do request no texto (offline)."""
    explicador = ExplicadorClinico(LlmSimulada(), estrategia="few_shot")
    laudo, saida = explicador.gerar_laudo(caso_exemplo)
    # Campos tipados exigidos.
    assert saida.provedor == "mock"
    assert saida.modelo
    assert saida.latencia_ms >= 0.0
    assert saida.tokens_prompt > 0
    assert saida.tokens_completacao > 0
    # Interpolação fiel do payload.
    assert "94.0%" in laudo.texto_explicacao          # probabilidade
    assert "35.0%" in laudo.texto_explicacao          # limiar
    assert "raio_pior" in laudo.texto_explicacao      # top-3 SHAP
    assert "90.0%" in laudo.texto_explicacao and "99.0%" in laudo.texto_explicacao  # IC Wilson


def test_registro_providers_mapeia_urls_e_modelos():
    from src.llm.explainer import PROVIDERS

    assert PROVIDERS["groq"].url_base == "https://api.groq.com/openai/v1"
    assert PROVIDERS["groq"].modelo_padrao == "openai/gpt-oss-120b"
    assert PROVIDERS["gemini"].url_base == "https://generativelanguage.googleapis.com/v1beta/openai/"
    assert PROVIDERS["gemini"].modelo_padrao == "gemini-2.5-flash"
    assert PROVIDERS["ollama"].url_base == "http://localhost:11434/v1"
    assert PROVIDERS["ollama"].modelo_padrao == "qwen3:8b"
    assert PROVIDERS["ollama"].chave_api_padrao == "ollama"
    assert PROVIDERS["openrouter"].url_base == "https://openrouter.ai/api/v1"


def test_obter_llm_forca_mock_sob_pytest(monkeypatch):
    """Sob pytest, mesmo com LLM_PROVIDER=groq, deve retornar o mock (sem rede)."""
    from src.llm.explainer import LlmSimulada, obter_llm

    monkeypatch.setenv("LLM_PROVIDER", "groq")
    llm = obter_llm()
    assert isinstance(llm, LlmSimulada)


def test_obter_llm_mock_explicito():
    from src.llm.explainer import LlmSimulada, obter_llm

    assert isinstance(obter_llm("mock"), LlmSimulada)


def test_cliente_sem_chave_falha_claramente(monkeypatch):
    """Provedor cloud sem chave deve falhar com mensagem clara (não silenciosa)."""
    from src.llm.explainer import ClienteLlm

    for var in ("LLM_API_KEY", "GROQ_API_KEY"):
        monkeypatch.delenv(var, raising=False)
    with pytest.raises(ValueError):
        ClienteLlm("groq")


def test_resolver_intervalo_politica_por_provedor(monkeypatch):
    from src.llm.evaluator import resolver_intervalo

    monkeypatch.delenv("LLM_EVAL_DELAY_SECONDS", raising=False)
    assert resolver_intervalo("mock") == 0.0
    assert resolver_intervalo("ollama") == 0.0
    assert resolver_intervalo("groq") == 2.0
    assert resolver_intervalo("gemini") == 2.0
    # override explícito
    assert resolver_intervalo("groq", intervalo=0.5) == 0.5
    # override por ambiente
    monkeypatch.setenv("LLM_EVAL_DELAY_SECONDS", "1.5")
    assert resolver_intervalo("groq") == 1.5


def test_avaliador_nao_espera_para_mock(caso_exemplo):
    """Com provider mock, o intervalo é 0.0s (avaliação rápida, sem sleep)."""
    import time

    from src.llm.evaluator import AvaliadorLaudos

    def fabrica(estrategia):
        return ExplicadorClinico(LlmSimulada(), estrategia=estrategia)

    ev = AvaliadorLaudos(fabrica)
    casos = [caso_exemplo.model_copy(update={"id_caso": f"C{i}"}) for i in range(4)]
    t0 = time.perf_counter()
    avaliacoes = ev.avaliar_casos_teste(casos)
    decorrido = time.perf_counter() - t0
    assert len(avaliacoes) == 8  # 4 casos x 2 estratégias
    assert decorrido < 1.0  # sem sleeps para mock
