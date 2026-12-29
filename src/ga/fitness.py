"""Função de aptidão clínica para o Algoritmo Genético.

A aptidão é avaliada **exclusivamente** com validação cruzada out-of-fold
(``StratifiedKFold``) sobre ``(X_train, y_train)`` — nunca sobre validação ou
teste. Isso garante ausência de vazamento de dados: os conjuntos de validação e
teste só são tocados depois da evolução, respectivamente para calibrar o limiar
e para reportar as métricas finais.

Fórmula (alinhada ao problema médico):

.. code-block:: text

    aptidao = media_cv_recall
              - peso_penalidade * max(0.0, 0.90 - media_cv_especificidade)
              - 0.01 * tempo_ajuste_normalizado

O termo de especificidade evita classificadores degenerados (que rotulam tudo
como maligno para maximizar o recall).
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import numpy as np
from sklearn.metrics import recall_score
from sklearn.model_selection import StratifiedKFold

# Piso de especificidade clínico herdado da Fase 1.
ESPECIFICIDADE_MINIMA: float = 0.90

# Chaves do cache em disco (mantidas em inglês para preservar caches existentes).
_CHAVES_CACHE = (
    "fitness", "mean_cv_recall", "mean_cv_specificity",
    "mean_fit_time", "normalized_fit_time", "penalidade_especificidade",
)


@dataclass
class ResultadoAptidao:
    """Resultado detalhado de uma avaliação de aptidão."""

    aptidao: float
    media_cv_recall: float
    media_cv_especificidade: float
    tempo_ajuste_medio: float
    tempo_ajuste_normalizado: float
    penalidade_especificidade: float

    def para_dict(self) -> dict[str, float]:
        """Serializa no formato do cache (chaves em inglês, retrocompatível)."""
        return {
            "fitness": self.aptidao,
            "mean_cv_recall": self.media_cv_recall,
            "mean_cv_specificity": self.media_cv_especificidade,
            "mean_fit_time": self.tempo_ajuste_medio,
            "normalized_fit_time": self.tempo_ajuste_normalizado,
            "penalidade_especificidade": self.penalidade_especificidade,
        }

    @classmethod
    def do_dict(cls, dados: dict[str, Any]) -> "ResultadoAptidao":
        """Reconstrói a partir do dicionário do cache (chaves em inglês)."""
        return cls(
            aptidao=float(dados["fitness"]),
            media_cv_recall=float(dados["mean_cv_recall"]),
            media_cv_especificidade=float(dados["mean_cv_specificity"]),
            tempo_ajuste_medio=float(dados["mean_fit_time"]),
            tempo_ajuste_normalizado=float(dados["normalized_fit_time"]),
            penalidade_especificidade=float(dados["penalidade_especificidade"]),
        )


def calcular_aptidao(
    recall: float,
    especificidade: float,
    tempo_ajuste: float,
    peso_penalidade: float = 1.0,
    especificidade_minima: float = ESPECIFICIDADE_MINIMA,
    tempo_ajuste_normalizado: float = 0.0,
) -> ResultadoAptidao:
    """Calcula a aptidão clínica a partir das métricas já agregadas.

    Separada da CV para ser testável de forma pura e determinística.
    """
    penalidade = peso_penalidade * max(0.0, especificidade_minima - especificidade)
    aptidao = recall - penalidade - 0.01 * tempo_ajuste_normalizado
    return ResultadoAptidao(
        aptidao=float(aptidao),
        media_cv_recall=float(recall),
        media_cv_especificidade=float(especificidade),
        tempo_ajuste_medio=float(tempo_ajuste),
        tempo_ajuste_normalizado=float(tempo_ajuste_normalizado),
        penalidade_especificidade=float(penalidade),
    )


class AvaliadorAptidao:
    """Avalia um pipeline via CV out-of-fold restrita ao conjunto de treino.

    Parâmetros
    ----------
    X_treino, y_treino:
        Dados de treino. **Nenhum outro conjunto** é usado na CV.
    construir_pipeline:
        Callable que recebe um ``dict`` de hiperparâmetros e devolve um pipeline
        scikit-learn (imputer → [scaler] → modelo).
    num_folds:
        Número de folds do ``StratifiedKFold``.
    peso_penalidade:
        Peso da penalidade por especificidade abaixo do piso.
    especificidade_minima:
        Piso de especificidade (default 0.90, herdado da Fase 1).
    n_jobs:
        Paralelismo opcional dos folds via ``joblib`` (``None``/1 = serial).
    semente:
        Semente do ``StratifiedKFold``.
    diretorio_cache:
        Diretório opcional para cache em disco (persistente entre execuções).
        Cada avaliação vira um ``.json`` com hash de (tag, params, cv, seed).
    rotulo_cache:
        Rótulo do cache (ex.: nome do modelo) para separar espaços de busca.
    """

    def __init__(
        self,
        X_treino,
        y_treino,
        construir_pipeline: Callable[[dict[str, Any]], Any],
        num_folds: int = 5,
        peso_penalidade: float = 1.0,
        especificidade_minima: float = ESPECIFICIDADE_MINIMA,
        n_jobs: int | None = None,
        semente: int = 42,
        diretorio_cache: "Path | str | None" = None,
        rotulo_cache: str = "",
    ):
        self.X_treino = X_treino
        self.y_treino = np.asarray(y_treino)
        self.construir_pipeline = construir_pipeline
        self.num_folds = num_folds
        self.peso_penalidade = peso_penalidade
        self.especificidade_minima = especificidade_minima
        self.n_jobs = n_jobs
        self.semente = semente
        self.rotulo_cache = rotulo_cache

        # Cache por hash de hiperparâmetros (memoization em memória).
        self._cache: dict[str, ResultadoAptidao] = {}
        # Referência de tempo para normalizar (maior ajuste observado).
        self._maior_tempo_ajuste: float = 1e-9

        # Cache em disco (opcional).
        self.diretorio_cache = Path(diretorio_cache) if diretorio_cache else None
        if self.diretorio_cache is not None:
            self.diretorio_cache.mkdir(parents=True, exist_ok=True)
        self._acertos_disco = 0

    # ------------------------------------------------------------------ #
    def _chave_cache(self, params: dict[str, Any]) -> str:
        itens = sorted((k, repr(v)) for k, v in params.items())
        return repr(itens)

    def _caminho_disco(self, chave: str) -> "Path":
        import hashlib

        h = hashlib.sha256(
            f"{self.rotulo_cache}|{chave}|cv={self.num_folds}|seed={self.semente}".encode()
        ).hexdigest()[:24]
        return self.diretorio_cache / f"{h}.json"  # type: ignore[union-attr]

    def _carregar_disco(self, chave: str) -> "ResultadoAptidao | None":
        if self.diretorio_cache is None:
            return None
        caminho = self._caminho_disco(chave)
        if not caminho.exists():
            return None
        try:
            import json

            dados = json.loads(caminho.read_text(encoding="utf-8"))
            self._acertos_disco += 1
            return ResultadoAptidao.do_dict(dados)
        except Exception:
            return None

    def _gravar_disco(self, chave: str, resultado: "ResultadoAptidao") -> None:
        if self.diretorio_cache is None:
            return
        try:
            import json

            self._caminho_disco(chave).write_text(
                json.dumps(resultado.para_dict(), ensure_ascii=False), encoding="utf-8"
            )
        except Exception:
            pass

    def _avaliar_fold(self, params, idx_treino, idx_valid) -> tuple[float, float, float]:
        pipeline = self.construir_pipeline(params)
        X_tr = self.X_treino.iloc[idx_treino] if hasattr(self.X_treino, "iloc") else self.X_treino[idx_treino]
        X_va = self.X_treino.iloc[idx_valid] if hasattr(self.X_treino, "iloc") else self.X_treino[idx_valid]
        y_tr = self.y_treino[idx_treino]
        y_va = self.y_treino[idx_valid]

        t0 = time.perf_counter()
        pipeline.fit(X_tr, y_tr)
        tempo_ajuste = time.perf_counter() - t0

        # Limiar 0.5 no fold (a calibração de limiar acontece na validação, após o AG).
        y_pred = pipeline.predict(X_va)
        recall = recall_score(y_va, y_pred, zero_division=0)
        especificidade = _especificidade(y_va, y_pred)
        return recall, especificidade, tempo_ajuste

    def avaliar(self, params: dict[str, Any]) -> ResultadoAptidao:
        """Avalia ``params`` via CV out-of-fold, com cache em memória e em disco."""
        chave = self._chave_cache(params)
        if chave in self._cache:
            return self._cache[chave]

        # Cache em disco (persistente entre execuções).
        em_disco = self._carregar_disco(chave)
        if em_disco is not None:
            self._cache[chave] = em_disco
            return em_disco

        skf = StratifiedKFold(
            n_splits=self.num_folds, shuffle=True, random_state=self.semente
        )
        splits = list(skf.split(self.X_treino, self.y_treino))

        if self.n_jobs and self.n_jobs != 1:
            from joblib import Parallel, delayed

            resultados = Parallel(n_jobs=self.n_jobs)(
                delayed(self._avaliar_fold)(params, tr, va) for tr, va in splits
            )
        else:
            resultados = [self._avaliar_fold(params, tr, va) for tr, va in splits]

        recalls = [r[0] for r in resultados]
        especificidades = [r[1] for r in resultados]
        tempos = [r[2] for r in resultados]

        tempo_medio = float(np.mean(tempos))
        self._maior_tempo_ajuste = max(self._maior_tempo_ajuste, tempo_medio)
        tempo_normalizado = tempo_medio / self._maior_tempo_ajuste if self._maior_tempo_ajuste > 0 else 0.0

        resultado = calcular_aptidao(
            recall=float(np.mean(recalls)),
            especificidade=float(np.mean(especificidades)),
            tempo_ajuste=tempo_medio,
            peso_penalidade=self.peso_penalidade,
            especificidade_minima=self.especificidade_minima,
            tempo_ajuste_normalizado=tempo_normalizado,
        )
        self._cache[chave] = resultado
        self._gravar_disco(chave, resultado)
        return resultado

    # ------------------------------------------------------------------ #
    @property
    def num_avaliacoes(self) -> int:
        """Número de avaliações únicas em memória (cache misses)."""
        return len(self._cache)

    @property
    def acertos_disco(self) -> int:
        """Número de avaliações recuperadas do cache em disco."""
        return self._acertos_disco


def _especificidade(y_true, y_pred) -> float:
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    tn = int(((y_pred == 0) & (y_true == 0)).sum())
    fp = int(((y_pred == 1) & (y_true == 0)).sum())
    denom = tn + fp
    return tn / denom if denom else 0.0
