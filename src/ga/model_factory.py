"""Fábrica de pipelines para o AG, espelhando o catálogo da Fase 1.

Reutiliza os **mesmos 4 algoritmos** e o mesmo pré-processamento da Fase 1
(``SimpleImputer(median) → [StandardScaler] → modelo``), com
``class_weight="balanced"`` nos três modelos que o suportam. A única diferença é
que os hiperparâmetros vêm do cromossomo do AG, e não de um ``GridSearchCV``.
"""

from __future__ import annotations

from typing import Any

from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from ..config import RANDOM_STATE

# Metadados por modelo: usa scaler? é ponderado por classe? (idênticos à Fase 1)
MODELOS_META: dict[str, dict[str, bool]] = {
    "Regressão Logística": {"escalar": True, "ponderado": True},
    "Random Forest": {"escalar": False, "ponderado": True},
    "SVM (RBF)": {"escalar": True, "ponderado": True},
    "KNN": {"escalar": True, "ponderado": False},
}


def construir_estimador(modelo: str, params: dict[str, Any], random_state: int = RANDOM_STATE):
    """Instancia o estimador do ``modelo`` com os hiperparâmetros do cromossomo."""
    if modelo == "Regressão Logística":
        return LogisticRegression(
            max_iter=1000, class_weight="balanced", random_state=random_state, **params
        )
    if modelo == "Random Forest":
        # scikit-learn: None (auto) não é aceito em max_features via dict; usa "sqrt"/"log2"/None
        return RandomForestClassifier(
            class_weight="balanced", random_state=random_state, **params
        )
    if modelo == "SVM (RBF)":
        return SVC(
            kernel="rbf", probability=True, class_weight="balanced",
            random_state=random_state, **params,
        )
    if modelo == "KNN":
        return KNeighborsClassifier(**params)
    raise ValueError(f"Modelo desconhecido: {modelo!r}")


def construir_pipeline(modelo: str, params: dict[str, Any], random_state: int = RANDOM_STATE) -> Pipeline:
    """Pipeline ``imputer → [scaler] → modelo`` com os hiperparâmetros dados."""
    meta = MODELOS_META[modelo]
    etapas: list[tuple[str, Any]] = [("imputer", SimpleImputer(strategy="median"))]
    if meta["escalar"]:
        etapas.append(("scaler", StandardScaler()))
    etapas.append(("modelo", construir_estimador(modelo, params, random_state)))
    return Pipeline(etapas)


def fabrica_pipeline(modelo: str, random_state: int = RANDOM_STATE):
    """Devolve um ``construir_pipeline(params) -> Pipeline`` para o ``modelo``.

    Compatível com :class:`src.ga.fitness.AvaliadorAptidao`.
    """

    def _fabrica(params: dict[str, Any]) -> Pipeline:
        return construir_pipeline(modelo, params, random_state=random_state)

    return _fabrica
