"""Testes de ausência de vazamento de dados na função de aptidão do AG.

Garante que a validação cruzada do AG usa **apenas** ``(X_treino, y_treino)`` e
que os conjuntos de validação e teste nunca são tocados durante a evolução.
"""

from __future__ import annotations

import numpy as np
import pytest

from src.ga.fitness import AvaliadorAptidao, calcular_aptidao


def _fabrica_pipeline_dummy(params):
    """Fábrica de pipeline mínima para exercitar o avaliador sem custo."""
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler

    return Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("modelo", LogisticRegression(max_iter=1000, C=params.get("C", 1.0))),
    ])


def test_aptidao_usa_apenas_dados_de_treino(dados_split):
    """Se passarmos só o treino, o avaliador nunca vê val/teste.

    Construímos o avaliador apenas com ``(X_treino, y_treino)`` e verificamos que
    ele funciona e não depende de outros conjuntos. Em seguida confirmamos que o
    tamanho usado na CV é exatamente o do treino.
    """
    X_tr = dados_split["X_treino"]
    y_tr = dados_split["y_treino"]

    ev = AvaliadorAptidao(X_tr, y_tr, _fabrica_pipeline_dummy, num_folds=5, semente=42)
    assert len(ev.X_treino) == len(X_tr)
    assert len(ev.y_treino) == len(y_tr)

    res = ev.avaliar({"C": 1.0})
    assert np.isfinite(res.aptidao)
    assert 0.0 <= res.media_cv_recall <= 1.0
    assert 0.0 <= res.media_cv_especificidade <= 1.0


def test_aptidao_nao_recebe_validacao_ou_teste(dados_split):
    """O avaliador não guarda referência a val/teste (proteção estrutural)."""
    ev = AvaliadorAptidao(
        dados_split["X_treino"], dados_split["y_treino"],
        _fabrica_pipeline_dummy, num_folds=5, semente=42,
    )
    # Não há atributos apontando para validação/teste.
    for attr in ("X_val", "X_teste", "y_val", "y_teste"):
        assert not hasattr(ev, attr)

    # Os tamanhos batem com o treino (70%), não com val/teste (15% cada).
    n_total = len(dados_split["df"])
    assert len(ev.X_treino) == len(dados_split["X_treino"])
    assert len(ev.X_treino) != len(dados_split["X_val"])
    assert abs(len(ev.X_treino) / n_total - 0.70) < 0.02


def test_aptidao_cache_evita_reavaliacao(dados_split):
    ev = AvaliadorAptidao(
        dados_split["X_treino"], dados_split["y_treino"],
        _fabrica_pipeline_dummy, num_folds=3, semente=42,
    )
    ev.avaliar({"C": 1.0})
    n1 = ev.num_avaliacoes
    ev.avaliar({"C": 1.0})  # mesmo params -> cache hit
    assert ev.num_avaliacoes == n1


def test_aptidao_penaliza_baixa_especificidade():
    """Aptidão deve cair quando a especificidade fica abaixo do piso de 90%."""
    bom = calcular_aptidao(recall=0.95, especificidade=0.95, tempo_ajuste=0.1, tempo_ajuste_normalizado=0.0)
    ruim = calcular_aptidao(recall=0.95, especificidade=0.50, tempo_ajuste=0.1, tempo_ajuste_normalizado=0.0)
    assert ruim.aptidao < bom.aptidao
    assert ruim.penalidade_especificidade > 0.0


def test_aptidao_penalidade_zero_acima_do_piso():
    res = calcular_aptidao(recall=0.90, especificidade=0.92, tempo_ajuste=0.1, tempo_ajuste_normalizado=0.0)
    assert res.penalidade_especificidade == 0.0
    assert res.aptidao == pytest.approx(0.90, abs=1e-9)


def test_cache_disco_reaproveita_avaliacoes(dados_split, tmp_path):
    """Duas execuções com o mesmo cache em disco não recalculam (acertos_disco > 0)."""
    ev1 = AvaliadorAptidao(
        dados_split["X_treino"], dados_split["y_treino"], _fabrica_pipeline_dummy,
        num_folds=3, semente=42, diretorio_cache=tmp_path, rotulo_cache="teste",
    )
    ev1.avaliar({"C": 1.0})
    ev2 = AvaliadorAptidao(
        dados_split["X_treino"], dados_split["y_treino"], _fabrica_pipeline_dummy,
        num_folds=3, semente=42, diretorio_cache=tmp_path, rotulo_cache="teste",
    )
    ev2.avaliar({"C": 1.0})
    assert ev2.acertos_disco >= 1
