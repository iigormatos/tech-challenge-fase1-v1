"""Configuração compartilhada dos testes (fixtures)."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

# Garante que a raiz do projeto esteja no sys.path.
RAIZ = Path(__file__).resolve().parents[1]
if str(RAIZ) not in sys.path:
    sys.path.insert(0, str(RAIZ))


@pytest.fixture(scope="session")
def dados_split():
    """Carrega os dados e devolve o split 70/15/15 (mesma partição da Fase 1)."""
    from src.data import carregar_dados, dividir_treino_val_teste

    df = carregar_dados()
    X_tr, X_val, X_te, y_tr, y_val, y_te = dividir_treino_val_teste(df)
    return {
        "df": df,
        "X_treino": X_tr, "X_val": X_val, "X_teste": X_te,
        "y_treino": y_tr, "y_val": y_val, "y_teste": y_te,
    }


@pytest.fixture(scope="session")
def caso_exemplo():
    """Payload de exemplo para testes de LLM/grounding."""
    from src.llm.schemas import ContribuicaoShap, DadosTriagemPaciente

    return DadosTriagemPaciente(
        id_caso="TESTE-001",
        nome_modelo="Random Forest",
        probabilidade_predita=0.94,
        limiar_decisao=0.35,
        alerta_triagem=True,
        ic_wilson_recall=(0.90, 0.99),
        fatores_shap=[
            ContribuicaoShap(
                nome_atributo="raio_pior", valor_paciente=25.1,
                mediana_benigno=13.0, mediana_maligno=20.0,
                valor_shap=0.41, direcao="risco",
            ),
            ContribuicaoShap(
                nome_atributo="pontos_concavos_pior", valor_paciente=0.2,
                mediana_benigno=0.02, mediana_maligno=0.1,
                valor_shap=0.33, direcao="risco",
            ),
            ContribuicaoShap(
                nome_atributo="textura_pior", valor_paciente=30.0,
                mediana_benigno=25.0, mediana_maligno=32.0,
                valor_shap=0.18, direcao="risco",
            ),
        ],
        observacoes_clinicas="Paciente com nódulo palpável em quadrante superior.",
    )
