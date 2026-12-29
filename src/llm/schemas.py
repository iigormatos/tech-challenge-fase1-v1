"""Contratos de entrada/saída do módulo de interpretação por LLM.

Define o payload que descreve um caso clínico (predição + SHAP local + nota de
confiabilidade estatística) e a resposta estruturada esperada da LLM. O campo
opcional ``observacoes_clinicas`` (com alias ``clinical_notes``) é a preparação
arquitetural explícita para a fusão com prontuários, anamnese e laudos em texto
livre no Módulo 3.
"""

from __future__ import annotations

from typing import Literal, Optional

from pydantic import AliasChoices, BaseModel, ConfigDict, Field


class ContribuicaoShap(BaseModel):
    """Contribuição SHAP de um único atributo biométrico para o caso."""

    nome_atributo: str = Field(..., description="Nome do atributo biométrico (ex.: 'raio_pior').")
    valor_paciente: float = Field(..., description="Valor da medida para a paciente.")
    mediana_benigno: float = Field(
        ..., description="Mediana da feature no grupo benigno do treino."
    )
    mediana_maligno: float = Field(
        ..., description="Mediana da feature no grupo maligno do treino."
    )
    valor_shap: float = Field(
        ..., description="Valor SHAP local (positivo empurra p/ maligno)."
    )
    direcao: Literal["risco", "protecao"] = Field(
        ..., description="Direção do impacto: aumenta ('risco') ou reduz ('protecao') a suspeita."
    )


class DadosTriagemPaciente(BaseModel):
    """Payload completo de um caso a ser explicado pela LLM."""

    model_config = ConfigDict(protected_namespaces=(), populate_by_name=True)

    id_caso: str = Field(..., description="Identificador único do caso.")
    nome_modelo: str = Field(..., description="Nome do modelo de diagnóstico usado.")
    probabilidade_predita: float = Field(
        ..., ge=0.0, le=1.0, description="Probabilidade prevista de malignidade."
    )
    limiar_decisao: float = Field(
        ..., ge=0.0, le=1.0,
        description="Limiar de decisão calibrado na validação (especificidade >= 0.90).",
    )
    alerta_triagem: bool = Field(
        ..., description="True se probabilidade_predita >= limiar_decisao (alerta de triagem)."
    )
    ic_wilson_recall: tuple[float, float] = Field(
        ..., description="IC de Wilson (95%) do recall do modelo no conjunto de teste."
    )
    fatores_shap: list[ContribuicaoShap] = Field(
        ..., min_length=1, description="Top features SHAP locais (ordenadas por |shap|)."
    )
    observacoes_clinicas: Optional[str] = Field(
        default=None,
        validation_alias=AliasChoices("observacoes_clinicas", "clinical_notes"),
        description=(
            "Notas clínicas em texto livre (anamnese, laudo, prontuário). "
            "Preparação para a fusão multimodal do Módulo 3. Alias retrocompatível: clinical_notes."
        ),
    )

    def top_k(self, k: int = 3) -> list[ContribuicaoShap]:
        """Retorna as ``k`` features SHAP de maior magnitude absoluta."""
        return sorted(self.fatores_shap, key=lambda f: abs(f.valor_shap), reverse=True)[:k]


class LaudoInterpretativo(BaseModel):
    """Resposta estruturada da LLM (com metadados de rastreabilidade)."""

    model_config = ConfigDict(protected_namespaces=())

    id_caso: str
    nome_modelo: str
    estrategia_prompt: Literal["zero_shot", "few_shot"]
    texto_explicacao: str = Field(..., description="Explicação clínica em linguagem natural.")
    fidelidade_valida: bool = Field(
        default=False, description="Resultado do verificador determinístico de fidelidade factual."
    )
    provedor: str = Field(default="mock", description="Provedor de LLM usado.")
