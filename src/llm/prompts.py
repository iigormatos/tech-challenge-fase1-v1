"""Prompt engineering médico: técnicas zero-shot e few-shot.

Ambas recebem um :class:`DadosTriagemPaciente` e produzem o par
``(prompt_sistema, prompt_usuario)`` para a LLM. A versão few-shot embute
diretrizes médicas, dois exemplos calibrados (alta suspeita e caso limítrofe) e
uma estrutura de resposta fixa em quatro seções.
"""

from __future__ import annotations

from .schemas import ContribuicaoShap, DadosTriagemPaciente


# --------------------------------------------------------------------------- #
# Formatação de contexto
# --------------------------------------------------------------------------- #
def _fmt_pct(x: float) -> str:
    return f"{x * 100:.1f}%"


def _fmt_bloco_shap(req: DadosTriagemPaciente, k: int = 5) -> str:
    linhas = []
    for f in req.top_k(k):
        linhas.append(
            f"- {f.nome_atributo}: valor da paciente = {f.valor_paciente:.3f} "
            f"(mediana benigno = {f.mediana_benigno:.3f}, "
            f"mediana maligno = {f.mediana_maligno:.3f}); "
            f"SHAP = {f.valor_shap:+.4f} → impacto de {f.direcao}"
        )
    return "\n".join(linhas)


def _fmt_bloco_caso(req: DadosTriagemPaciente) -> str:
    ci_low, ci_high = req.ic_wilson_recall
    alerta = "SIM" if req.alerta_triagem else "NÃO"
    bloco = (
        f"case_id: {req.id_caso}\n"
        f"modelo: {req.nome_modelo}\n"
        f"probabilidade de malignidade: {_fmt_pct(req.probabilidade_predita)}\n"
        f"limiar de decisão (especificidade >= 0.90): {_fmt_pct(req.limiar_decisao)}\n"
        f"alerta de triagem: {alerta}\n"
        f"recall do modelo no teste (IC Wilson 95%): "
        f"[{_fmt_pct(ci_low)}, {_fmt_pct(ci_high)}]\n"
        f"top features SHAP:\n{_fmt_bloco_shap(req)}"
    )
    if req.observacoes_clinicas:
        bloco += f"\nnotas clínicas (texto livre): {req.observacoes_clinicas}"
    return bloco


# --------------------------------------------------------------------------- #
# Diretrizes médicas (compartilhadas)
# --------------------------------------------------------------------------- #
_DIRETRIZES_MEDICAS = (
    "Você é um assistente de apoio à triagem diagnóstica de câncer de mama. "
    "Regras obrigatórias:\n"
    "1. NUNCA afirme um diagnóstico histopatológico definitivo sem biópsia; "
    "você é uma ferramenta de apoio à decisão, não substitui o médico.\n"
    "2. NUNCA invente ou extrapole números que não estejam no payload "
    "(probabilidade, limiar, SHAP, recall/IC). Use exatamente os valores fornecidos.\n"
    "3. Seja claro, objetivo e acionável para o profissional de saúde.\n"
    "4. Destaque sempre que um resultado negativo não descarta malignidade "
    "(risco de falso negativo)."
)


# --------------------------------------------------------------------------- #
# Zero-shot
# --------------------------------------------------------------------------- #
def montar_prompt_zero_shot(req: DadosTriagemPaciente) -> tuple[str, str]:
    """Instrução direta de explicação clínica do caso (sem exemplos)."""
    prompt_sistema = (
        "Você é um assistente de IA que explica resultados de modelos de "
        "diagnóstico de câncer de mama para médicos. Seja claro e objetivo."
    )
    prompt_usuario = (
        "Explique clinicamente o resultado do modelo de triagem abaixo, em "
        "linguagem natural, destacando os fatores biométricos mais relevantes "
        "e a confiabilidade estatística do modelo.\n\n"
        f"{_fmt_bloco_caso(req)}"
    )
    return prompt_sistema, prompt_usuario


# --------------------------------------------------------------------------- #
# Few-shot
# --------------------------------------------------------------------------- #
_EXEMPLO_ALTO = (
    "EXEMPLO 1 (alta suspeita):\n"
    "case_id: EXEMPLO_ALTO | modelo: Random Forest | probabilidade de malignidade: 94.0% | "
    "limiar: 35.0% | alerta: SIM | recall (IC 95%): [90.0%, 99.0%]\n"
    "top SHAP: raio_pior (+0.41, risco), pontos_concavos_pior (+0.33, risco), "
    "textura_pior (+0.18, risco)\n"
    "RESPOSTA:\n"
    "Síntese da Triagem: caso com alta suspeita de malignidade (94.0%, acima do limiar de 35.0%); "
    "alerta de triagem acionado.\n"
    "Fatores Biométricos Determinantes (SHAP): os maiores núcleos (raio_pior) e a maior "
    "irregularidade de contorno (pontos_concavos_pior) empurram fortemente para malignidade.\n"
    "Confiabilidade Estatística do Modelo: recall no teste de 90.0% a 99.0% (IC Wilson 95%).\n"
    "Conduta Clínica Sugerida: priorizar avaliação especializada e considerar biópsia; "
    "correlacionar com imagem e exame clínico."
)

_EXEMPLO_LIMIAR = (
    "EXEMPLO 2 (caso limítrofe):\n"
    "case_id: EXEMPLO_LIMIAR | modelo: SVM (RBF) | probabilidade de malignidade: 33.0% | "
    "limiar: 35.0% | alerta: NÃO | recall (IC 95%): [88.0%, 98.0%]\n"
    "top SHAP: suavidade_media (-0.05, protecao), textura_media (+0.04, risco), "
    "simetria_media (-0.02, protecao)\n"
    "RESPOSTA:\n"
    "Síntese da Triagem: resultado limítrofe, logo abaixo do limiar (33.0% vs 35.0%); "
    "sem alerta automático, mas requer atenção.\n"
    "Fatores Biométricos Determinantes (SHAP): contribuições pequenas e mistas; "
    "suavidade e simetria reduzem levemente a suspeita, textura a eleva de forma discreta.\n"
    "Confiabilidade Estatística do Modelo: recall no teste de 88.0% a 98.0% (IC Wilson 95%).\n"
    "Conduta Clínica Sugerida: acompanhamento e correlação clínica; repetir/estender "
    "investigação se houver achados suspeitos, pois um resultado negativo não descarta malignidade."
)


def montar_prompt_few_shot(req: DadosTriagemPaciente) -> tuple[str, str]:
    """System prompt com diretrizes médicas + 2 exemplos + estrutura de resposta."""
    prompt_sistema = (
        _DIRETRIZES_MEDICAS
        + "\n\nEstruture SEMPRE a resposta nestas quatro seções, nesta ordem:\n"
        "**Síntese da Triagem**\n"
        "**Fatores Biométricos Determinantes (SHAP)**\n"
        "**Confiabilidade Estatística do Modelo (Recall e IC de Wilson)**\n"
        "**Conduta Clínica Sugerida**\n\n"
        "Siga o padrão dos exemplos abaixo:\n\n"
        f"{_EXEMPLO_ALTO}\n\n{_EXEMPLO_LIMIAR}"
    )
    prompt_usuario = (
        "Explique o caso de triagem abaixo seguindo exatamente a estrutura e as "
        "regras solicitadas.\n\n"
        f"{_fmt_bloco_caso(req)}"
    )
    return prompt_sistema, prompt_usuario


ESTRATEGIAS_PROMPT = {
    "zero_shot": montar_prompt_zero_shot,
    "few_shot": montar_prompt_few_shot,
}


def montar_prompt(req: DadosTriagemPaciente, estrategia: str = "few_shot") -> tuple[str, str]:
    """Seleciona a estratégia de prompt e devolve ``(sistema, usuario)``."""
    if estrategia not in ESTRATEGIAS_PROMPT:
        raise ValueError(f"Estratégia desconhecida: {estrategia!r}. Use {list(ESTRATEGIAS_PROMPT)}.")
    return ESTRATEGIAS_PROMPT[estrategia](req)
