"""Provedores de LLM para geração de laudos clínicos.

Comunicação com LLM pré-treinada no padrão **OpenAI-compatible** via SDK oficial
``openai``. Um único cliente genérico serve Groq, Gemini, Ollama e OpenRouter —
troca-se apenas ``LLM_PROVIDER`` (e, opcionalmente, ``LLM_BASE_URL`` /
``LLM_API_KEY`` / ``LLM_MODEL``) **sem alterar código**.

Variáveis de ambiente (``.env`` carregado automaticamente via ``python-dotenv``):

- ``LLM_PROVIDER``    : ``mock`` (default) | ``groq`` | ``gemini`` | ``ollama`` | ``openrouter``
- ``LLM_BASE_URL``    : sobrescreve a URL base do provedor
- ``LLM_API_KEY``     : sobrescreve a chave (fallback por provedor, ex.: ``GROQ_API_KEY``)
- ``LLM_MODEL``       : sobrescreve o modelo padrão do provedor
- ``LLM_TEMPERATURE`` : default ``0.2``

O ``LlmSimulada`` é determinístico, não faz rede e interpola os dados reais
do :class:`DadosTriagemPaciente` — usado em testes (``pytest``) e demos.
"""

from __future__ import annotations

import hashlib
import os
import sys
import time
from dataclasses import dataclass
from typing import Optional

# Carrega .env (silencioso se ausente / python-dotenv não instalado).
try:  # pragma: no cover - trivial
    from dotenv import load_dotenv

    load_dotenv()
except Exception:  # pragma: no cover
    pass

from .prompts import montar_prompt
from .schemas import DadosTriagemPaciente, LaudoInterpretativo

# Detecta execução sob pytest para forçar o mock (sem chamadas de rede).
_EXECUTANDO_PYTEST = "pytest" in sys.modules or bool(os.getenv("PYTEST_CURRENT_TEST"))

# --------------------------------------------------------------------------- #
# Configuração dos provedores OpenAI-compatible
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class ConfiguracaoProvedor:
    url_base: str
    modelo_padrao: str
    env_chave_api: Optional[str] = None
    chave_api_padrao: Optional[str] = None


PROVIDERS: dict[str, ConfiguracaoProvedor] = {
    "groq": ConfiguracaoProvedor(
        url_base="https://api.groq.com/openai/v1",
        modelo_padrao="openai/gpt-oss-120b",
        env_chave_api="GROQ_API_KEY",
    ),
    "gemini": ConfiguracaoProvedor(
        url_base="https://generativelanguage.googleapis.com/v1beta/openai/",
        modelo_padrao="gemini-2.5-flash",
        env_chave_api="GEMINI_API_KEY",
    ),
    "ollama": ConfiguracaoProvedor(
        url_base="http://localhost:11434/v1",
        modelo_padrao="qwen3:8b",
        chave_api_padrao="ollama",
    ),
    "openrouter": ConfiguracaoProvedor(
        url_base="https://openrouter.ai/api/v1",
        modelo_padrao="meta-llama/llama-3.3-70b-instruct",
        env_chave_api="OPENROUTER_API_KEY",
    ),
}

TEMPERATURA_PADRAO = float(os.getenv("LLM_TEMPERATURE", "0.2"))


# --------------------------------------------------------------------------- #
# Saída tipada
# --------------------------------------------------------------------------- #
@dataclass
class SaidaLlm:
    """Saída tipada de um provedor de LLM (pronta para observabilidade).

    ``texto_explicacao`` é o texto clínico; ``text`` é mantido como alias de
    compatibilidade. ``latencia_ms`` alimenta diretamente
    :mod:`src.monitoring.observability` e ``POST /explain``.
    """

    texto_explicacao: str
    provedor: str = "mock"
    modelo: str = "mock"
    tokens_prompt: int = 0
    tokens_completacao: int = 0
    latencia_ms: float = 0.0

    @property
    def text(self) -> str:  # compatibilidade retroativa
        return self.texto_explicacao


# --------------------------------------------------------------------------- #
# Mock determinístico (testes / demo offline)
# --------------------------------------------------------------------------- #
class LlmSimulada:
    """LLM simulada, determinística e offline.

    Interpola os **dados reais** do :class:`DadosTriagemPaciente`
    (probabilidade, limiar com especificidade >= 90%, top-3 features SHAP, IC de
    Wilson e nota de suporte à triagem) para validar o pipeline de ponta a ponta
    sem rede. Quando chamado apenas com ``(sistema, usuario)``, faz *fallback*
    parseando o prompt, preservando compatibilidade.
    """

    provedor = "mock"

    def __init__(self, semente: int = 42, modelo: str = "mock-clinical"):
        self.semente = semente
        self.modelo = modelo

    def _hash(self, texto: str) -> str:
        return hashlib.sha256(f"{self.semente}:{texto}".encode()).hexdigest()[:8]

    def generate(
        self,
        sistema: str,
        usuario: str,
        req: Optional[DadosTriagemPaciente] = None,
    ) -> SaidaLlm:
        t0 = time.perf_counter()
        if req is not None:
            texto = self._renderizar_do_request(req, sistema)
        else:
            texto = self._renderizar_do_prompt(sistema, usuario)
        latencia_ms = (time.perf_counter() - t0) * 1000.0
        return SaidaLlm(
            texto_explicacao=texto,
            provedor=self.provedor,
            modelo=self.modelo,
            tokens_prompt=len(sistema.split()) + len(usuario.split()),
            tokens_completacao=len(texto.split()),
            latencia_ms=latencia_ms,
        )

    # ------------------------------------------------------------------ #
    def _renderizar_do_request(self, req: DadosTriagemPaciente, sistema: str) -> str:
        prob = f"{req.probabilidade_predita * 100:.1f}"
        lim = f"{req.limiar_decisao * 100:.1f}"
        lo, hi = req.ic_wilson_recall
        ci = f"{lo * 100:.1f}%–{hi * 100:.1f}%"
        alerta = "SIM" if req.alerta_triagem else "NÃO"
        top3 = ", ".join(f.nome_atributo for f in req.top_k(3)) or "(sem features)"
        nota = (
            "alerta de triagem acionado" if req.alerta_triagem
            else "sem alerta automático (resultado abaixo do limiar)"
        )
        return self._compor(sistema, prob, lim, ci, alerta, top3, nota, req.id_caso)

    def _renderizar_do_prompt(self, sistema: str, usuario: str) -> str:
        import re

        probs = re.findall(r"probabilidade de malignidade: ([\d.]+)%", usuario)
        limiar = re.findall(r"limiar de decisão \(especificidade >= 0.90\): ([\d.]+)%", usuario)
        recall_ci = re.findall(r"\[([\d.]+)%, ([\d.]+)%\]", usuario)
        alerta = "SIM" if "alerta de triagem: SIM" in usuario else "NÃO"
        features = re.findall(r"- ([\w_]+): valor da paciente", usuario)
        prob = probs[0] if probs else "?"
        lim = limiar[0] if limiar else "?"
        ci = f"{recall_ci[0][0]}%–{recall_ci[0][1]}%" if recall_ci else "?"
        top3 = ", ".join(features[:3]) if features else "(sem features)"
        nota = "alerta de triagem acionado" if alerta == "SIM" else "sem alerta automático"
        return self._compor(sistema, prob, lim, ci, alerta, top3, nota, None)

    def _compor(self, sistema, prob, lim, ci, alerta, top3, nota, id_caso) -> str:
        estrategia = "few_shot" if "EXEMPLO 1" in sistema else "zero_shot"
        rodape = f"[mock:{estrategia}:{self._hash(str(id_caso) + prob + lim)}]"

        if estrategia == "few_shot":
            return (
                f"**Síntese da Triagem**\n"
                f"Probabilidade de malignidade de {prob}% frente ao limiar de decisão de "
                f"{lim}% (especificidade >= 90%). Alerta de triagem: {alerta} ({nota}).\n\n"
                f"**Fatores Biométricos Determinantes (SHAP)**\n"
                f"Principais atributos: {top3}. Contribuições calculadas por SHAP local.\n\n"
                f"**Confiabilidade Estatística do Modelo (Recall e IC de Wilson)**\n"
                f"Recall no teste com IC de Wilson (95%): {ci}. Nota de suporte à decisão "
                f"baseada no piso de especificidade de 90%.\n\n"
                f"**Conduta Clínica Sugerida**\n"
                f"Recomenda-se correlacionar com exame clínico e imagem e considerar biópsia; "
                f"um resultado negativo não descarta malignidade. A decisão final é do médico. {rodape}"
            )

        # zero_shot: texto corrido, menos estruturado e sem salvaguardas explícitas.
        return (
            f"O modelo estimou probabilidade de malignidade de {prob}% (limiar {lim}%, "
            f"alerta: {alerta}). As features mais relevantes foram {top3}. "
            f"Recall no teste: {ci}. {rodape}"
        )


# --------------------------------------------------------------------------- #
# Cliente OpenAI-compatible (Groq / Gemini / Ollama / OpenRouter)
# --------------------------------------------------------------------------- #
class ClienteLlm:
    """Cliente genérico para APIs compatíveis com OpenAI.

    Um único código serve todos os provedores; a diferença fica só em
    ``url_base``/``modelo``/``chave_api``. Configura
    ``OpenAI(base_url=..., api_key=..., timeout=45.0, max_retries=3)``.
    """

    def __init__(
        self,
        provedor: str,
        url_base: Optional[str] = None,
        chave_api: Optional[str] = None,
        modelo: Optional[str] = None,
        temperatura: Optional[float] = None,
    ):
        if provedor not in PROVIDERS:
            raise ValueError(f"Provedor desconhecido: {provedor!r}. Use {list(PROVIDERS)}.")
        cfg = PROVIDERS[provedor]
        self.provedor = provedor
        self.url_base = url_base or os.getenv("LLM_BASE_URL") or cfg.url_base
        self.modelo = modelo or os.getenv("LLM_MODEL") or cfg.modelo_padrao
        self.temperatura = TEMPERATURA_PADRAO if temperatura is None else temperatura

        chave_resolvida = (
            chave_api
            or os.getenv("LLM_API_KEY")
            or (os.getenv(cfg.env_chave_api) if cfg.env_chave_api else None)
            or cfg.chave_api_padrao
        )
        if not chave_resolvida:
            raise ValueError(
                f"Chave ausente para o provedor '{provedor}'. Defina LLM_API_KEY ou "
                f"{cfg.env_chave_api} no ambiente/.env."
            )
        self.chave_api = chave_resolvida

        try:
            from openai import OpenAI  # type: ignore
        except ImportError as exc:  # pragma: no cover
            raise ImportError(
                "Instale o SDK 'openai>=1.50.0' para usar provedores reais de LLM."
            ) from exc

        self._cliente = OpenAI(
            base_url=self.url_base,
            api_key=self.chave_api,
            timeout=45.0,
            max_retries=3,
        )

    def generate(
        self,
        sistema: str,
        usuario: str,
        req: Optional[DadosTriagemPaciente] = None,
    ) -> SaidaLlm:  # pragma: no cover - requer rede/chave
        t0 = time.perf_counter()
        resp = self._cliente.chat.completions.create(
            model=self.modelo,
            messages=[
                {"role": "system", "content": sistema},
                {"role": "user", "content": usuario},
            ],
            temperature=self.temperatura,
        )
        latencia_ms = (time.perf_counter() - t0) * 1000.0
        usage = getattr(resp, "usage", None)
        conteudo = resp.choices[0].message.content or ""
        return SaidaLlm(
            texto_explicacao=conteudo,
            provedor=self.provedor,
            modelo=self.modelo,
            tokens_prompt=getattr(usage, "prompt_tokens", 0) if usage else 0,
            tokens_completacao=getattr(usage, "completion_tokens", 0) if usage else 0,
            latencia_ms=latencia_ms,
        )


# --------------------------------------------------------------------------- #
# Fábrica por ambiente
# --------------------------------------------------------------------------- #
def obter_llm(provedor: Optional[str] = None) -> object:
    """Instancia o provedor de LLM conforme ``LLM_PROVIDER`` (env) ou argumento.

    Valores: ``mock`` (default seguro), ``groq``, ``gemini``, ``ollama``,
    ``openrouter``. Durante o ``pytest`` força ``mock`` (sem rede).
    """
    provedor = (provedor or os.getenv("LLM_PROVIDER") or "mock").lower()
    if _EXECUTANDO_PYTEST and provedor != "mock":
        # Garante que a suíte de testes nunca faça chamadas de rede.
        provedor = "mock"
    if provedor == "mock":
        return LlmSimulada()
    if provedor in PROVIDERS:
        return ClienteLlm(provedor)
    raise ValueError(f"LLM_PROVIDER desconhecido: {provedor!r}. Use {['mock', *PROVIDERS]}.")


def provedor_de(llm: object) -> str:
    """Retorna o nome do provedor de um objeto LLM (para a política de intervalo)."""
    return getattr(llm, "provedor", "mock")


# --------------------------------------------------------------------------- #
# Orquestração
# --------------------------------------------------------------------------- #
class ExplicadorClinico:
    """Orquestra prompt + LLM + montagem do laudo estruturado."""

    def __init__(self, llm: object, estrategia: str = "few_shot"):
        self.llm = llm
        self.estrategia = estrategia

    def gerar_laudo(
        self, req: DadosTriagemPaciente
    ) -> tuple[LaudoInterpretativo, SaidaLlm]:
        sistema, usuario = montar_prompt(req, self.estrategia)
        saida: SaidaLlm = self.llm.generate(sistema, usuario, req=req)  # type: ignore[attr-defined]
        laudo = LaudoInterpretativo(
            id_caso=req.id_caso,
            nome_modelo=req.nome_modelo,
            estrategia_prompt=self.estrategia,  # type: ignore[arg-type]
            texto_explicacao=saida.texto_explicacao,
            fidelidade_valida=False,  # preenchido pelo avaliador
            provedor=saida.provedor,
        )
        return laudo, saida
