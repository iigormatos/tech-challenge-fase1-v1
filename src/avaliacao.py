"""Avaliação clínica reutilizável (Fase 1 + Fase 2).

Concentra helpers que a Fase 1 tinha duplicados nos notebooks, para uso no
notebook 03 e em ``scripts/build_artifacts.py``:

- :func:`escolher_limiar` — calibra o limiar na validação (especificidade >= piso).
- :func:`ic_recall_wilson` — IC de Wilson (95%) do recall.
- :func:`avaliar` — métricas completas dado um pipeline + limiar.
- :func:`comparar_modelos` — tabela modelos originais vs otimizados.
"""

from __future__ import annotations

from typing import Any, Optional

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from statsmodels.stats.proportion import proportion_confint

PISO_ESPECIFICIDADE: float = 0.90


def escolher_limiar(pipeline, X_val, y_val, piso_especificidade: float = PISO_ESPECIFICIDADE) -> float:
    """Maior recall na validação sujeito a especificidade >= piso (default 0.90)."""
    y_val = np.asarray(y_val)
    probs = pipeline.predict_proba(X_val)[:, 1]
    melhor_lim, melhor_rec = 0.5, -1.0
    for lim in np.linspace(0.01, 0.99, 99):
        pred = (probs >= lim).astype(int)
        tn = int(((pred == 0) & (y_val == 0)).sum())
        fp = int(((pred == 1) & (y_val == 0)).sum())
        tp = int(((pred == 1) & (y_val == 1)).sum())
        pos = int((y_val == 1).sum())
        espec = tn / (tn + fp) if (tn + fp) else 0.0
        rec = tp / pos if pos else 0.0
        if espec >= piso_especificidade and rec > melhor_rec:
            melhor_rec, melhor_lim = rec, float(lim)
    return melhor_lim


def ic_recall_wilson(y_true, y_pred) -> tuple[float, float]:
    """IC de Wilson (95%) para o recall da classe positiva (maligno)."""
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    tp = int(((y_pred == 1) & (y_true == 1)).sum())
    n = int((y_true == 1).sum())
    if n == 0:
        return (0.0, 0.0)
    low, high = proportion_confint(tp, n, method="wilson")
    return float(low), float(high)


def avaliar(pipeline, X, y, limiar: float) -> dict[str, Any]:
    """Métricas completas de classificação para um pipeline e limiar."""
    y = np.asarray(y)
    probs = pipeline.predict_proba(X)[:, 1]
    pred = (probs >= limiar).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    ic_low, ic_high = ic_recall_wilson(y, pred)
    return {
        "recall": float(recall_score(y, pred, zero_division=0)),
        "recall_ic": (ic_low, ic_high),
        "precision": float(precision_score(y, pred, zero_division=0)),
        "f1": float(f1_score(y, pred, zero_division=0)),
        "especificidade": float(tn / (tn + fp)) if (tn + fp) else 0.0,
        "roc_auc": float(roc_auc_score(y, probs)),
        "pr_auc": float(average_precision_score(y, probs)),
        "falsos_negativos": int(fn),
        "verdadeiros_positivos": int(tp),
        "verdadeiros_negativos": int(tn),
        "falsos_positivos": int(fp),
    }


def linha_resultado(res: dict[str, Any], modelo: str, conjunto: str) -> dict[str, Any]:
    """Formata uma linha de tabela comparativa."""
    lo, hi = res["recall_ic"]
    return {
        "Modelo": modelo,
        "Conjunto": conjunto,
        "Recall maligno": round(res["recall"], 3),
        "IC recall (Wilson)": f"[{lo:.2f}, {hi:.2f}]",
        "Precision": round(res["precision"], 3),
        "F1": round(res["f1"], 3),
        "Especificidade": round(res["especificidade"], 3),
        "ROC-AUC": round(res["roc_auc"], 3),
        "PR-AUC": round(res["pr_auc"], 3),
        "FN": res["falsos_negativos"],
    }
