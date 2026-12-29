"""Gera todos os artefatos da Fase 2 (figuras + notebooks executados).

Executa, de forma reprodutível:

1. Os 3 experimentos do Algoritmo Genético para os 4 modelos de diagnóstico.
2. A tabela comparativa Modelos Originais (Fase 1) vs Otimizados (Fase 2) com
   IC de Wilson no teste.
3. A demonstração e avaliação das interpretações da LLM (zero-shot vs few-shot).
4. Figuras (dpi=150) em ``reports/figures/`` e tabelas em ``reports/``.
5. ``jupyter nbconvert --to notebook --execute --inplace`` nos notebooks, para
   deixar saídas visíveis no GitHub.

Uso::

    python scripts/build_artifacts.py            # artefatos + executa notebooks
    python scripts/build_artifacts.py --no-nb    # só artefatos (sem nbconvert)
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

# Garante a raiz do projeto no sys.path quando rodado como script.
RAIZ = Path(__file__).resolve().parents[1]
if str(RAIZ) not in sys.path:
    sys.path.insert(0, str(RAIZ))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from src.config import PROJECT_ROOT
from src.experiments_fase2 import (
    DIR_FIGURAS,
    DIR_RELATORIOS,
    avaliar_llm,
    comparar_original_vs_otimizado,
    exemplo_clinical_notes,
    gerar_casos_llm,
    plot_convergencia,
    rodar_experimentos_ag,
)

DPI = 150


def _plot_comparativo(tabela: pd.DataFrame, out_path: Path) -> Path:
    """Barras agrupadas de recall (com IC) por modelo e abordagem."""
    fig, ax = plt.subplots(figsize=(12, 6))
    modelos = tabela["Modelo"].unique()
    abordagens = tabela["Abordagem"].unique()
    largura = 0.8 / len(abordagens)
    import numpy as np

    for i, ab in enumerate(abordagens):
        subset = tabela[tabela["Abordagem"] == ab]
        x = np.arange(len(modelos))
        recalls = [subset[subset["Modelo"] == m]["Recall maligno"].values[0]
                   if not subset[subset["Modelo"] == m].empty else 0 for m in modelos]
        ax.bar(x + i * largura, recalls, largura, label=ab)
    ax.set_xticks(np.arange(len(modelos)) + largura * (len(abordagens) - 1) / 2)
    ax.set_xticklabels(modelos, rotation=15)
    ax.set_ylabel("Recall maligno (teste)")
    ax.set_ylim(0, 1.05)
    ax.set_title("Modelos Originais (Fase 1) vs Otimizados (Fase 2 - AG)")
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=DPI)
    plt.close(fig)
    return out_path


def gerar_artefatos() -> dict:
    """Roda AG + comparação + avaliação LLM e salva figuras/tabelas."""
    print("==> Rodando experimentos do Algoritmo Genético (3 configs x 4 modelos)...")
    resultados_ag = rodar_experimentos_ag()

    print("==> Comparando modelos originais (Fase 1) vs otimizados (Fase 2)...")
    tabela = comparar_original_vs_otimizado(resultados_ag)
    csv_cmp = DIR_RELATORIOS / "comparativo_fase1_vs_fase2.csv"
    tabela.to_csv(csv_cmp, index=False)
    fig_cmp = _plot_comparativo(tabela, DIR_FIGURAS / "comparativo_fase1_vs_fase2.png")

    print("==> Curvas de convergência do AG...")
    fig_conv = plot_convergencia(resultados_ag, DIR_FIGURAS / "ag_convergencia.png")

    print("==> Gerando casos representativos e avaliando a LLM (zero vs few-shot)...")
    casos = gerar_casos_llm(resultados_ag, n_casos=8)
    llm_out = avaliar_llm(casos)
    print(f"   provedor LLM: {llm_out.get('provider')}")

    print("==> Exemplo com clinical_notes (ponte para o Módulo 3)...")
    exemplo = exemplo_clinical_notes(resultados_ag)

    # Exporta o histórico completo do AG por modelo/experimento.
    linhas_hist = []
    for modelo, por_exp in resultados_ag.items():
        for exp_nome, res in por_exp.items():
            for h in res["history"]:
                linhas_hist.append({"modelo": modelo, "experimento": exp_nome, **h})
    csv_hist = DIR_RELATORIOS / "ag_historico.csv"
    pd.DataFrame(linhas_hist).to_csv(csv_hist, index=False)

    print(f"   -> {csv_cmp}")
    print(f"   -> {csv_hist}")
    print(f"   -> {llm_out['csv']}")
    print(f"   -> {fig_cmp}")
    print(f"   -> {fig_conv}")
    print(f"   -> {llm_out['figura']}")
    if exemplo:
        print(f"   -> {exemplo['arquivo']} (grounding={exemplo['grounding_valid']})")
    return {
        "resultados_ag": resultados_ag,
        "tabela": tabela,
        "llm": llm_out,
        "exemplo": exemplo,
    }


def executar_notebooks() -> None:
    """Executa os notebooks in-place via nbconvert (saídas visíveis no GitHub)."""
    notebooks = ["notebooks/01_principal.ipynb", "notebooks/03_otimizacao_ag_e_llm.ipynb"]
    for nb in notebooks:
        caminho = PROJECT_ROOT / nb
        if not caminho.exists():
            print(f"   (pulado: {nb} não existe)")
            continue
        print(f"==> Executando {nb} ...")
        subprocess.run(
            [
                sys.executable, "-m", "jupyter", "nbconvert",
                "--to", "notebook", "--execute", "--inplace",
                "--ExecutePreprocessor.timeout=1800",
                str(caminho),
            ],
            check=True,
            cwd=str(PROJECT_ROOT),
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Gera artefatos da Fase 2.")
    parser.add_argument("--no-nb", action="store_true", help="Não executar notebooks.")
    args = parser.parse_args()

    DIR_FIGURAS.mkdir(parents=True, exist_ok=True)
    DIR_RELATORIOS.mkdir(parents=True, exist_ok=True)

    gerar_artefatos()
    if not args.no_nb:
        executar_notebooks()
    print("\nConcluído.")


if __name__ == "__main__":
    main()
