"""Orquestração dos experimentos da Fase 2 (AG + comparação + LLM).

Reúne funções de alto nível usadas tanto por ``notebooks/03_otimizacao_ag_e_llm.ipynb``
quanto por ``scripts/build_artifacts.py``:

- :func:`rodar_experimentos_ag` — roda as 3 configurações do AG para os 4 modelos.
- :func:`comparar_original_vs_otimizado` — GridSearchCV (Fase 1) vs AG (Fase 2),
  com IC de Wilson no teste.
- :func:`gerar_casos_llm` — seleciona 8 casos representativos do teste (TP/TN/FP/limítrofes).
- :func:`avaliar_llm` — compara zero_shot vs few_shot e exporta tabela + figura.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pandas as pd

from .avaliacao import avaliar, escolher_limiar, linha_resultado
from .config import PROJECT_ROOT, RANDOM_STATE
from .data import carregar_dados, dividir_treino_val_teste
from .ga.chromosome import espacos_busca_por_modelo
from .ga.fitness import AvaliadorAptidao
from .ga.model_factory import MODELOS_META, construir_estimador, fabrica_pipeline
from .ga.optimizer import ConfiguracaoAG, OtimizadorGenetico, experimentos_padrao

DIR_FIGURAS = PROJECT_ROOT / "reports" / "figures"
DIR_RELATORIOS = PROJECT_ROOT / "reports"
# Cache em disco do AG (persistente entre execuções; fora do controle de versão).
DIR_CACHE_AG = PROJECT_ROOT / ".cache" / "ag"

# Grades da Fase 1 (para reconstruir os "modelos originais" no comparativo).
GRADES_FASE1: dict[str, dict[str, list]] = {
    "Regressão Logística": {"modelo__C": [0.01, 0.1, 1, 10]},
    "Random Forest": {"modelo__n_estimators": [200, 400], "modelo__max_depth": [None, 5, 10]},
    "SVM (RBF)": {"modelo__C": [0.1, 1, 10], "modelo__gamma": ["scale", "auto"]},
    "KNN": {"modelo__n_neighbors": [3, 5, 7, 9, 11]},
}


# --------------------------------------------------------------------------- #
# 1. AG por modelo
# --------------------------------------------------------------------------- #
def rodar_experimentos_ag(
    modelos: Optional[list[str]] = None,
    experiments: Optional[list[ConfiguracaoAG]] = None,
    cv_splits: int = 5,
    cache_dir: Optional[Path] = DIR_CACHE_AG,
) -> dict[str, dict[str, dict[str, Any]]]:
    """Roda as 3 configs do AG para cada modelo. Retorna resultados por modelo/exp.

    Usa cache em disco (``cache_dir``) para evitar reavaliações redundantes entre
    execuções. Os estimadores rodam com ``n_jobs=1`` (threads) para evitar
    contenção; o paralelismo, se houver, fica em um único nível externo.
    """
    df = carregar_dados()
    X_tr, X_val, X_te, y_tr, y_val, y_te = dividir_treino_val_teste(df)
    spaces = espacos_busca_por_modelo()
    modelos = modelos or list(spaces.keys())
    experiments = experiments or experimentos_padrao()

    resultados: dict[str, dict[str, dict[str, Any]]] = {}
    for modelo in modelos:
        resultados[modelo] = {}
        for cfg in experiments:
            avaliador = AvaliadorAptidao(
                X_tr, y_tr, fabrica_pipeline(modelo), num_folds=cv_splits,
                semente=RANDOM_STATE, n_jobs=1,
                diretorio_cache=cache_dir, rotulo_cache=modelo,
            )
            otimizador = OtimizadorGenetico(spaces[modelo], avaliador, cfg)
            melhor = otimizador.executar()

            # Refit do melhor no treino e calibração de limiar na validação.
            from .ga.model_factory import construir_pipeline

            pipe = construir_pipeline(modelo, melhor.params())
            pipe.fit(X_tr, y_tr)
            limiar = escolher_limiar(pipe, X_val, y_val)
            res_te = avaliar(pipe, X_te, y_te, limiar)

            resultados[modelo][cfg.nome] = {
                "history": otimizador.historico_como_registros(),
                "best_params": melhor.params(),
                "best_fitness": melhor.aptidao,
                "limiar": limiar,
                "teste": res_te,
                "pipeline": pipe,
                "cache_disk_hits": avaliador.acertos_disco,
                "cache_unique_evals": avaliador.num_avaliacoes,
            }
    return resultados


# --------------------------------------------------------------------------- #
# 2. Comparação original (GridSearchCV) vs otimizado (AG)
# --------------------------------------------------------------------------- #
def _treinar_original_grid(modelo: str, X_tr, y_tr):
    """Reconstrói o modelo 'original' da Fase 1 via GridSearchCV(recall)."""
    from sklearn.model_selection import GridSearchCV, StratifiedKFold

    from .ga.model_factory import construir_pipeline

    base_params = {}
    pipe = construir_pipeline(modelo, base_params)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    grade = GRADES_FASE1[modelo]
    busca = GridSearchCV(pipe, grade, scoring="recall", cv=cv, n_jobs=1)
    busca.fit(X_tr, y_tr)
    return busca.best_estimator_, busca.best_params_


def comparar_original_vs_otimizado(
    resultados_ag: dict[str, dict[str, dict[str, Any]]],
    experimento: Optional[str] = None,
) -> pd.DataFrame:
    """Tabela comparativa: modelos originais (Fase 1) vs otimizados (Fase 2)."""
    df = carregar_dados()
    X_tr, X_val, X_te, y_tr, y_val, y_te = dividir_treino_val_teste(df)

    linhas = []
    for modelo, por_exp in resultados_ag.items():
        # --- Original (Fase 1 - GridSearchCV) ---
        pipe_orig, _params = _treinar_original_grid(modelo, X_tr, y_tr)
        lim_orig = escolher_limiar(pipe_orig, X_val, y_val)
        r_orig = avaliar(pipe_orig, X_te, y_te, lim_orig)
        linha = linha_resultado(r_orig, modelo, "Teste")
        linha["Abordagem"] = "Original (Fase 1 - GridSearchCV)"
        linhas.append(linha)

        # --- Otimizado (Fase 2 - AG): melhor experimento por fitness ---
        if experimento:
            exp_nome = experimento
        else:
            exp_nome = max(por_exp, key=lambda e: por_exp[e]["best_fitness"])
        r_ag = por_exp[exp_nome]["teste"]
        linha_ag = linha_resultado(r_ag, modelo, "Teste")
        linha_ag["Abordagem"] = f"Otimizado (Fase 2 - AG, {exp_nome})"
        linhas.append(linha_ag)

    return pd.DataFrame(linhas)


# --------------------------------------------------------------------------- #
# 3. Casos representativos para avaliação da LLM
# --------------------------------------------------------------------------- #
def gerar_casos_llm(
    resultados_ag: dict[str, dict[str, dict[str, Any]]],
    n_casos: int = 8,
    modelo: Optional[str] = None,
):
    """Seleciona casos representativos do teste e monta DadosTriagemPaciente.

    Estratégia: escolhe o modelo com melhor fitness; sobre o teste, separa TP,
    TN, FP (zona de triagem) e casos limítrofes (probabilidade próxima do limiar).
    """
    from .api.service import ServicoModelo
    from .llm.schemas import ContribuicaoShap, DadosTriagemPaciente

    df = carregar_dados()
    X_tr, X_val, X_te, y_tr, y_val, y_te = dividir_treino_val_teste(df)

    # Escolhe modelo/experimento de melhor fitness (se não especificado).
    if modelo is None:
        modelo = max(
            resultados_ag,
            key=lambda m: max(resultados_ag[m][e]["best_fitness"] for e in resultados_ag[m]),
        )
    por_exp = resultados_ag[modelo]
    exp_nome = max(por_exp, key=lambda e: por_exp[e]["best_fitness"])
    entry = por_exp[exp_nome]
    pipe = entry["pipeline"]
    limiar = entry["limiar"]

    probs = pipe.predict_proba(X_te)[:, 1]
    y_te_arr = np.asarray(y_te)

    # Medianas de referência por classe (treino).
    medians = {}
    for col in X_tr.columns:
        medians[col] = {
            "benigno": float(X_tr.loc[y_tr == 0, col].median()),
            "maligno": float(X_tr.loc[y_tr == 1, col].median()),
        }

    # SHAP via serviço (reutiliza lógica de contribuições).
    svc = ServicoModelo.__new__(ServicoModelo)
    svc.pipeline = pipe
    svc.features = list(X_tr.columns)
    svc.medianas = medians
    svc._explicador = None
    svc.limiar = limiar
    svc.nome_modelo = modelo

    def _montar(idx, rotulo):
        X_row = X_te.iloc[[idx]]
        contribs = svc.contribuicoes_shap(X_row)[:5]
        prob = float(probs[idx])
        return DadosTriagemPaciente(
            id_caso=f"{rotulo}-{idx}",
            nome_modelo=modelo,
            probabilidade_predita=prob,
            limiar_decisao=limiar,
            alerta_triagem=bool(prob >= limiar),
            ic_wilson_recall=entry["teste"]["recall_ic"],
            fatores_shap=[ContribuicaoShap(**c) for c in contribs],
            observacoes_clinicas=None,
        )

    # Índices por categoria.
    tp_idx = np.where((probs >= limiar) & (y_te_arr == 1))[0]
    tn_idx = np.where((probs < limiar) & (y_te_arr == 0))[0]
    fp_idx = np.where((probs >= limiar) & (y_te_arr == 0))[0]
    dist_limiar = np.abs(probs - limiar)
    borderline_idx = np.argsort(dist_limiar)[: max(2, n_casos // 4)]

    categorias = [
        ("TP", tp_idx), ("TN", tn_idx), ("FP", fp_idx), ("LIMIAR", borderline_idx),
    ]
    casos = []
    vistos = set()
    # distribui os casos entre as categorias
    per_cat = max(1, n_casos // len(categorias))
    for rotulo, idxs in categorias:
        for idx in list(idxs)[:per_cat]:
            if int(idx) in vistos:
                continue
            vistos.add(int(idx))
            casos.append(_montar(int(idx), rotulo))
    # completa até n_casos se necessário
    for idx in np.argsort(-probs):
        if len(casos) >= n_casos:
            break
        if int(idx) in vistos:
            continue
        vistos.add(int(idx))
        casos.append(_montar(int(idx), "EXTRA"))
    return casos[:n_casos]


# --------------------------------------------------------------------------- #
# 4. Avaliação da LLM (zero vs few shot)
# --------------------------------------------------------------------------- #
def avaliar_llm(
    casos,
    out_csv: Optional[Path] = None,
    out_fig: Optional[Path] = None,
    provider: Optional[str] = None,
):
    """Compara zero_shot vs few_shot e exporta tabela + figura comparativa.

    Usa o provedor de LLM configurado no ambiente/.env (``LLM_PROVIDER``); se
    indisponível (sem chave/erro de rede), cai para o ``MockClinicalLLM``
    determinístico. O intervalo entre chamadas (``LLM_EVAL_DELAY_SECONDS``) evita
    HTTP 429 nos provedores cloud gratuitos.
    """
    from .llm.evaluator import AvaliadorLaudos
    from .llm.explainer import ExplicadorClinico, obter_llm, provedor_de

    provider_real = provider or os.getenv("LLM_PROVIDER", "mock")
    llm = obter_llm(provider_real)
    provider_final = provedor_de(llm)

    def factory(strategy):
        return ExplicadorClinico(obter_llm(provider_real), estrategia=strategy)

    evaluator = AvaliadorLaudos(factory)
    evals = evaluator.avaliar_casos_teste(casos)
    tabela = evaluator.para_dataframe(evals)
    resumo = evaluator.resumo(evals)

    out_csv = out_csv or (DIR_RELATORIOS / "llm_avaliacao_comparativa.csv")
    out_fig = out_fig or (DIR_FIGURAS / "llm_avaliacao_comparativa.png")
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    out_fig.parent.mkdir(parents=True, exist_ok=True)
    tabela.to_csv(out_csv, index=False)
    evaluator.plotar_comparacao(evals, str(out_fig))
    return {"evaluations": evals, "tabela": tabela, "resumo": resumo,
            "csv": out_csv, "figura": out_fig, "provider": provider_final}


def exemplo_clinical_notes(resultados_ag: dict[str, dict[str, dict[str, Any]]]):
    """Demonstra o hook ``clinical_notes`` (ponte para dados textuais do Módulo 3).

    Pega o caso de maior probabilidade no teste, adiciona uma nota clínica em
    texto livre e gera a explicação via LLM configurada. Salva o texto em
    ``reports/llm_exemplo_clinical_notes.md``.
    """
    from .llm.explainer import ExplicadorClinico, obter_llm

    casos = gerar_casos_llm(resultados_ag, n_casos=1)
    if not casos:
        return None
    caso = casos[0].model_copy(update={
        "id_caso": "CLINICAL-NOTES-EXEMPLO",
        "observacoes_clinicas": (
            "Paciente de 54 anos, histórico familiar de câncer de mama (mãe), "
            "nódulo palpável endurecido em quadrante superior externo da mama "
            "direita; mamografia prévia BI-RADS 4. Sem queixas sistêmicas."
        ),
    })
    llm = obter_llm(os.getenv("LLM_PROVIDER", "mock"))
    resp, out = ExplicadorClinico(llm, estrategia="few_shot").gerar_laudo(caso)

    from .llm.evaluator import validar_fidelidade

    ok, _ = validar_fidelidade(caso, resp.texto_explicacao)
    out_md = DIR_RELATORIOS / "llm_exemplo_clinical_notes.md"
    out_md.write_text(
        "# Exemplo de explicação com `observacoes_clinicas` (Módulo 3)\n\n"
        f"**Provedor:** {out.provedor} · **Modelo:** {out.modelo} · "
        f"**Grounding válido:** {ok}\n\n"
        f"**Notas clínicas:** {caso.observacoes_clinicas}\n\n"
        f"**Probabilidade de malignidade:** {caso.probabilidade_predita:.3f} "
        f"(limiar {caso.limiar_decisao:.3f}) · alerta: {caso.alerta_triagem}\n\n"
        "## Explicação gerada\n\n"
        f"{resp.texto_explicacao}\n",
        encoding="utf-8",
    )
    return {"caso": caso, "resposta": resp, "output": out, "grounding_valid": ok,
            "arquivo": out_md}


# --------------------------------------------------------------------------- #
# 5. Figuras de convergência
# --------------------------------------------------------------------------- #
def plot_convergencia(resultados_ag: dict[str, dict[str, dict[str, Any]]], out_path: Path):
    """Curvas de convergência (best e mean fitness) dos experimentos por modelo."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    modelos = list(resultados_ag.keys())
    fig, axes = plt.subplots(len(modelos), 1, figsize=(10, 3.2 * len(modelos)), squeeze=False)
    for ax, modelo in zip(axes[:, 0], modelos):
        for exp_nome, res in resultados_ag[modelo].items():
            hist = res["history"]
            gens = [h["generation"] for h in hist]
            best = [h["best_fitness"] for h in hist]
            mean = [h["mean_fitness"] for h in hist]
            ax.plot(gens, best, marker="o", label=f"{exp_nome} (best)")
            ax.plot(gens, mean, linestyle="--", alpha=0.6, label=f"{exp_nome} (média)")
        ax.set_title(f"Convergência do AG — {modelo}")
        ax.set_xlabel("Geração")
        ax.set_ylabel("Fitness")
        ax.legend(fontsize=7)
        ax.grid(alpha=0.3)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path
