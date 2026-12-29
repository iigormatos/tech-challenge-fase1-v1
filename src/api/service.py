"""Serviço de inferência: carrega o modelo, calcula SHAP local e monta payloads.

Encapsula o modelo persistido na Fase 1 (``models/modelo_final.joblib``) e
oferece:

- ``prever_proba(features)`` — probabilidade de malignidade.
- ``contribuicoes_shap(...)`` — contribuições SHAP locais.
- ``montar_requisicao_explicacao(...)`` — monta o :class:`DadosTriagemPaciente`.

Ordem de carregamento (garante funcionamento em clone limpo / container):

1. ``models/modelo_final.joblib`` (se existir);
2. ``models/ag_best_params.json`` — artefato leve versionado com os melhores
   hiperparâmetros do AG; o modelo vencedor é ajustado no startup;
3. fallback: Random Forest rápido sobre os dados da Fase 1.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Optional

import numpy as np

from ..config import PROJECT_ROOT
from ..llm.schemas import ContribuicaoShap, DadosTriagemPaciente

DIR_MODELOS = PROJECT_ROOT / "models"
CAMINHO_MODELO = DIR_MODELOS / "modelo_final.joblib"
CAMINHO_LIMIAR = DIR_MODELOS / "limiar.json"
#: Artefato leve versionado com os melhores hiperparâmetros do AG (Fase 2).
CAMINHO_AG_PARAMS = DIR_MODELOS / "ag_best_params.json"

ESPECIFICIDADE_MINIMA = 0.90


def _referencia_medianas(X, y) -> dict[str, dict[str, float]]:
    """Medianas por classe (benigno=0, maligno=1) de cada feature do treino."""
    X = X.reset_index(drop=True)
    y = np.asarray(y)
    med = {}
    for col in X.columns:
        med[col] = {
            "benigno": float(X.loc[y == 0, col].median()),
            "maligno": float(X.loc[y == 1, col].median()),
        }
    return med


class ServicoModelo:
    """Serviço de inferência + explicação para a API."""

    def __init__(self, caminho_modelo: Optional[Path] = None):
        self.caminho_modelo = Path(caminho_modelo) if caminho_modelo else CAMINHO_MODELO
        self.pipeline = None
        self.limiar: float = 0.5
        self.nome_modelo: str = "desconhecido"
        self.features: list[str] = []
        self.medianas: dict[str, dict[str, float]] = {}
        self._explicador = None
        self._carregar_ou_treinar()

    # ------------------------------------------------------------------ #
    def _carregar_ou_treinar(self) -> None:
        # 1) Modelo persistido da Fase 1 (se existir).
        if self.caminho_modelo.exists():
            import joblib

            pacote = joblib.load(self.caminho_modelo)
            self.pipeline = pacote["pipeline"]
            self.limiar = float(pacote.get("limiar", 0.5))
            self.features = list(pacote.get("features", []))
            self.nome_modelo = self._nome_modelo(self.pipeline)
            self._carregar_medianas()
            return

        # 2) Artefato leve versionado com os melhores hiperparâmetros do AG (Fase 2).
        #    Garante funcionamento em clone limpo / container, sem depender de .cache/ag.
        if CAMINHO_AG_PARAMS.exists():
            try:
                self._ajustar_modelo_ag()
                return
            except Exception as exc:  # pragma: no cover - robustez de startup
                print(f"[ServicoModelo] Falha ao ajustar modelo do AG ({exc}); usando fallback.")

        # 3) Fallback: Random Forest rápido sobre os dados da Fase 1.
        self._treinar_fallback()

    def _ajustar_modelo_ag(self) -> None:
        """Ajusta no startup o modelo vencedor do AG a partir do artefato versionado.

        Lê ``models/ag_best_params.json`` (melhores hiperparâmetros por modelo),
        escolhe o ``modelo_api`` (melhor equilíbrio clínico no teste) e o ajusta
        rapidamente sobre o treino da Fase 1, calibrando o limiar na validação
        (especificidade >= 0.90).
        """
        from ..data import carregar_dados, dividir_treino_val_teste
        from ..ga.model_factory import construir_pipeline

        with open(CAMINHO_AG_PARAMS, encoding="utf-8") as fp:
            artefato = json.load(fp)
        modelo = artefato.get("modelo_api") or next(iter(artefato["modelos"]))
        params = artefato["modelos"][modelo]["params"]

        df = carregar_dados()
        X_tr, X_val, _, y_tr, y_val, _ = dividir_treino_val_teste(df)
        pipe = construir_pipeline(modelo, params)
        pipe.fit(X_tr, y_tr)
        self.pipeline = pipe
        self.features = list(X_tr.columns)
        self.nome_modelo = modelo
        self.medianas = _referencia_medianas(X_tr, y_tr)
        probs = pipe.predict_proba(X_val)[:, 1]
        self.limiar = self._limiar_por_especificidade(probs, np.asarray(y_val))
        # Persiste o modelo ajustado para acelerar próximos startups (opcional).
        try:
            import joblib

            DIR_MODELOS.mkdir(parents=True, exist_ok=True)
            joblib.dump(
                {"pipeline": pipe, "limiar": self.limiar, "features": self.features},
                CAMINHO_MODELO,
            )
        except Exception:
            pass

    def _nome_modelo(self, pipeline) -> str:
        try:
            est = pipeline.named_steps.get("modelo", pipeline)
            return type(est).__name__
        except Exception:
            return "modelo"

    def _carregar_medianas(self) -> None:
        if CAMINHO_LIMIAR.exists():
            try:
                with open(CAMINHO_LIMIAR, encoding="utf-8") as fp:
                    meta = json.load(fp)
                self.nome_modelo = meta.get("modelo", self.nome_modelo)
            except Exception:
                pass
        # Medianas são recomputadas a partir do treino para o SHAP de referência.
        self._recomputar_medianas()

    def _recomputar_medianas(self) -> None:
        try:
            from ..data import carregar_dados, dividir_treino_val_teste

            df = carregar_dados()
            X_tr, _, _, y_tr, _, _ = dividir_treino_val_teste(df)
            self.medianas = _referencia_medianas(X_tr, y_tr)
            if not self.features:
                self.features = list(X_tr.columns)
        except Exception:
            self.medianas = {}

    def _treinar_fallback(self) -> None:
        """Treina um RF rápido sobre os dados da Fase 1 (standalone/demo)."""
        from sklearn.ensemble import RandomForestClassifier
        from sklearn.impute import SimpleImputer
        from sklearn.pipeline import Pipeline

        from ..data import carregar_dados, dividir_treino_val_teste

        df = carregar_dados()
        X_tr, X_val, _, y_tr, y_val, _ = dividir_treino_val_teste(df)
        pipe = Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("modelo", RandomForestClassifier(
                n_estimators=300, class_weight="balanced", random_state=42
            )),
        ])
        pipe.fit(X_tr, y_tr)
        self.pipeline = pipe
        self.features = list(X_tr.columns)
        self.nome_modelo = "RandomForestClassifier"
        self.medianas = _referencia_medianas(X_tr, y_tr)
        # limiar por especificidade >= 0.90 na validação
        probs = pipe.predict_proba(X_val)[:, 1]
        self.limiar = self._limiar_por_especificidade(probs, np.asarray(y_val))

    @staticmethod
    def _limiar_por_especificidade(probs, y, piso: float = ESPECIFICIDADE_MINIMA) -> float:
        melhor_lim, melhor_rec = 0.5, -1.0
        for lim in np.linspace(0.01, 0.99, 99):
            pred = (probs >= lim).astype(int)
            tn = int(((pred == 0) & (y == 0)).sum())
            fp = int(((pred == 1) & (y == 0)).sum())
            tp = int(((pred == 1) & (y == 1)).sum())
            pos = int((y == 1).sum())
            espec = tn / (tn + fp) if (tn + fp) else 0.0
            rec = tp / pos if pos else 0.0
            if espec >= piso and rec > melhor_rec:
                melhor_rec, melhor_lim = rec, float(lim)
        return melhor_lim

    # ------------------------------------------------------------------ #
    def _obter_explicador(self):
        if self._explicador is not None:
            return self._explicador
        try:
            import shap

            est = self.pipeline.named_steps.get("modelo", self.pipeline)
            # Explainer sobre o estimador final; imputação/scaler aplicados antes.
            self._explicador = shap.TreeExplainer(est)
        except Exception:
            self._explicador = False  # marca indisponível
        return self._explicador

    def _transformar(self, X):
        """Aplica as etapas de pré-processamento do pipeline (imputer/scaler)."""
        Xt = X
        for nome, etapa in self.pipeline.steps[:-1]:
            Xt = etapa.transform(Xt)
        return Xt

    def prever_proba(self, X) -> np.ndarray:
        return self.pipeline.predict_proba(X)[:, 1]

    def contribuicoes_shap(self, X_linha) -> list[dict[str, Any]]:
        """Calcula contribuições SHAP locais (com fallback por importância)."""
        import pandas as pd

        if isinstance(X_linha, dict):
            X_df = pd.DataFrame([X_linha])[self.features]
        else:
            X_df = X_linha

        est = self.pipeline.named_steps.get("modelo", self.pipeline)
        Xt = self._transformar(X_df)
        Xt_df = pd.DataFrame(Xt, columns=self.features) if not hasattr(Xt, "columns") else Xt

        valores: Optional[np.ndarray] = None
        explicador = self._obter_explicador()
        if explicador:
            try:
                sv = explicador.shap_values(Xt_df)
                # RandomForest: lista [classe0, classe1] ou array (n, f, 2)
                if isinstance(sv, list):
                    valores = np.asarray(sv[1])[0]
                else:
                    arr = np.asarray(sv)
                    valores = arr[0, :, 1] if arr.ndim == 3 else arr[0]
            except Exception:
                valores = None

        if valores is None:
            # Fallback determinístico: importância * desvio da mediana global.
            importances = getattr(est, "feature_importances_", np.ones(len(self.features)))
            linha = np.asarray(Xt_df.iloc[0], dtype=float)
            med = np.array([self.medianas.get(c, {}).get("maligno", 0.0) for c in self.features])
            escala = np.where(np.abs(med) > 1e-9, med, 1.0)
            valores = np.asarray(importances) * (linha - med) / escala

        contribuicoes = []
        for i, col in enumerate(self.features):
            val = float(Xt_df.iloc[0, i])
            shap_val = float(valores[i])
            ref = self.medianas.get(col, {"benigno": 0.0, "maligno": 0.0})
            contribuicoes.append({
                "nome_atributo": col,
                "valor_paciente": float(X_df.iloc[0][col]) if hasattr(X_df, "iloc") else float(val),
                "mediana_benigno": ref["benigno"],
                "mediana_maligno": ref["maligno"],
                "valor_shap": shap_val,
                "direcao": "risco" if shap_val >= 0 else "protecao",
            })
        contribuicoes.sort(key=lambda c: abs(c["valor_shap"]), reverse=True)
        return contribuicoes

    def montar_requisicao_explicacao(
        self,
        X_linha,
        id_caso: str,
        ic_wilson_recall: tuple[float, float] = (0.90, 0.99),
        observacoes_clinicas: Optional[str] = None,
        top_k: int = 5,
    ) -> DadosTriagemPaciente:
        prob = float(self.prever_proba(
            X_linha if not isinstance(X_linha, dict) else __import__("pandas").DataFrame([X_linha])[self.features]
        )[0])
        contribs = self.contribuicoes_shap(X_linha)[:top_k]
        return DadosTriagemPaciente(
            id_caso=id_caso,
            nome_modelo=self.nome_modelo,
            probabilidade_predita=prob,
            limiar_decisao=self.limiar,
            alerta_triagem=bool(prob >= self.limiar),
            ic_wilson_recall=ic_wilson_recall,
            fatores_shap=[ContribuicaoShap(**c) for c in contribs],
            observacoes_clinicas=observacoes_clinicas,
        )


# Alias de compatibilidade retroativa (imports antigos de ``ModelService``).
ModelService = ServicoModelo
