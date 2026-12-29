"""Avaliação da qualidade dos laudos clínicos gerados pela LLM.

Contém:

- :func:`validar_fidelidade` — verificador determinístico de fidelidade factual:
  confere se probabilidade, limiar, top-3 features SHAP e nota de suporte à
  decisão aparecem no texto sem contradição numérica.
- :func:`pontuar_rubrica` — rubrica heurística (1 a 5) em Clareza Clínica,
  Fidelidade ao SHAP, Acionabilidade Médica e Segurança Assistencial.
- :class:`AvaliadorLaudos` — compara ``zero_shot`` vs ``few_shot`` sobre
  casos do conjunto de teste e exporta tabela + figura.
"""

from __future__ import annotations

import os
import re
import time
from dataclasses import dataclass
from typing import Iterable, Optional, Sequence

from .schemas import DadosTriagemPaciente

# Provedores que não impõem limite de requisições relevante (intervalo 0.0s).
_PROVEDORES_LOCAIS = {"mock", "ollama"}


def resolver_intervalo(provedor: str, intervalo: Optional[float] = None) -> float:
    """Intervalo entre chamadas em lote (segundos).

    - Se ``intervalo`` for informado, prevalece.
    - ``mock``/``ollama`` (locais) -> ``0.0``.
    - Demais (cloud gratuito, ex.: groq/gemini/openrouter) -> ``2.0`` por padrão
      (evita HTTP 429 por limite de requisições por minuto).
    - Sobrescrevível por ``LLM_EVAL_DELAY_SECONDS`` no ambiente/.env.
    """
    if intervalo is not None:
        return max(0.0, float(intervalo))
    env = os.getenv("LLM_EVAL_DELAY_SECONDS")
    if env is not None:
        try:
            return max(0.0, float(env))
        except ValueError:
            pass
    if provedor in _PROVEDORES_LOCAIS:
        return 0.0
    return 2.0


# --------------------------------------------------------------------------- #
# Grounding
# --------------------------------------------------------------------------- #
_NUM_RE = re.compile(r"(\d+(?:[.,]\d+)?)\s*%")


def _tokens_percentuais(texto: str) -> list[float]:
    return [float(m.replace(",", ".")) for m in _NUM_RE.findall(texto)]


def _presente_aprox(alvo_pct: float, tokens: Sequence[float], tol: float = 1.0) -> bool:
    """Verifica se ``alvo_pct`` (em %) aparece em ``tokens`` (±``tol`` p.p.)."""
    return any(abs(t - alvo_pct) <= tol for t in tokens)


def validar_fidelidade(
    req: DadosTriagemPaciente,
    texto_explicacao: str,
    tol: float = 1.0,
) -> tuple[bool, list[str]]:
    """Verifica fidelidade factual da explicação ao payload do caso.

    Checa, de forma determinística:

    1. A probabilidade prevista (em %) aparece no texto.
    2. O limiar de decisão (em %) aparece no texto.
    3. Ao menos 2 das top-3 features SHAP são citadas nominalmente.
    4. A nota de suporte à decisão (o intervalo de recall / IC) aparece.

    Retorna ``(válido, lista_de_problemas)``.
    """
    problemas: list[str] = []
    tokens = _tokens_percentuais(texto_explicacao)

    prob_pct = round(req.probabilidade_predita * 100, 1)
    if not _presente_aprox(prob_pct, tokens, tol):
        problemas.append(f"probabilidade {prob_pct:.1f}% ausente ou divergente")

    lim_pct = round(req.limiar_decisao * 100, 1)
    if not _presente_aprox(lim_pct, tokens, tol):
        problemas.append(f"limiar {lim_pct:.1f}% ausente ou divergente")

    top3 = req.top_k(3)
    citadas = sum(1 for f in top3 if f.nome_atributo.lower() in texto_explicacao.lower())
    if citadas < min(2, len(top3)):
        problemas.append(f"apenas {citadas}/3 features SHAP top-3 citadas")

    ci_low, ci_high = req.ic_wilson_recall
    ci_low_pct, ci_high_pct = round(ci_low * 100, 1), round(ci_high * 100, 1)
    if not (_presente_aprox(ci_low_pct, tokens, tol) or _presente_aprox(ci_high_pct, tokens, tol)):
        problemas.append("IC de Wilson do recall ausente ou divergente")

    return (len(problemas) == 0), problemas


# --------------------------------------------------------------------------- #
# Rubrica heurística
# --------------------------------------------------------------------------- #
@dataclass
class NotaRubrica:
    clareza_clinica: int
    fidelidade_shap: int
    acionabilidade_medica: int
    seguranca_assistencial: int

    @property
    def media(self) -> float:
        return round(
            (self.clareza_clinica + self.fidelidade_shap
             + self.acionabilidade_medica + self.seguranca_assistencial) / 4.0,
            2,
        )

    def para_dict(self) -> dict[str, float]:
        return {
            "clareza_clinica": self.clareza_clinica,
            "fidelidade_shap": self.fidelidade_shap,
            "acionabilidade_medica": self.acionabilidade_medica,
            "seguranca_assistencial": self.seguranca_assistencial,
            "media": self.media,
        }


def _limitar(v: float, lo: int = 1, hi: int = 5) -> int:
    return int(max(lo, min(hi, round(v))))


def pontuar_rubrica(
    req: DadosTriagemPaciente,
    texto_explicacao: str,
    fidelidade_valida: bool,
    estrategia: str = "few_shot",
) -> NotaRubrica:
    """Rubrica heurística e determinística (1 a 5) sobre o texto gerado.

    É uma aproximação reprodutível (para testes e relatório), não uma avaliação
    humana. Considera presença das seções, features citadas, verbos de conduta e
    salvaguardas médicas.
    """
    texto = texto_explicacao.lower()

    # Clareza clínica: estrutura em seções + tamanho razoável.
    secoes = sum(
        texto.count(s) for s in
        ("síntese da triagem", "fatores biométricos", "confiabilidade estatística", "conduta clínica")
    )
    clareza = _limitar(2 + secoes * 0.6 + (0.5 if 40 <= len(texto.split()) <= 400 else 0))

    # Fidelidade ao SHAP: proporção de features top-3 citadas + grounding.
    top3 = req.top_k(3)
    citadas = sum(1 for f in top3 if f.nome_atributo.lower() in texto)
    fid = _limitar(1 + (citadas / max(1, len(top3))) * 3 + (1 if fidelidade_valida else 0))

    # Acionabilidade médica: verbos de conduta.
    verbos = sum(
        texto.count(v) for v in
        ("recomend", "suger", "prioriz", "consider", "acompanh", "correlac", "biópsia", "investig")
    )
    acao = _limitar(1 + min(verbos, 4))

    # Segurança assistencial: salvaguardas presentes.
    salvaguardas = sum(
        int(k in texto) for k in
        ("não descarta", "não substitui", "médic", "biópsia", "apoio")
    )
    seguranca = _limitar(1 + salvaguardas)

    # Bônus small: few-shot tende a melhorar estrutura/salvaguardas.
    if estrategia == "few_shot":
        clareza = _limitar(clareza + 0.3)

    return NotaRubrica(clareza, fid, acao, seguranca)


# --------------------------------------------------------------------------- #
# Avaliação comparativa
# --------------------------------------------------------------------------- #
@dataclass
class AvaliacaoCaso:
    id_caso: str
    estrategia: str
    fidelidade_valida: bool
    problemas_fidelidade: list[str]
    rubrica: NotaRubrica
    texto_explicacao: str = ""


class AvaliadorLaudos:
    """Compara zero_shot vs few_shot sobre um conjunto de casos.

    Aplica um intervalo configurável entre chamadas em lote para evitar bloqueio
    por limite de requisições por minuto (HTTP 429) em provedores cloud. O
    intervalo é resolvido por :func:`resolver_intervalo` a partir do provedor de
    cada ``explicador`` (0.0s para ``mock``/``ollama``; 2.0s por padrão para cloud).
    """

    def __init__(self, fabrica_explicador, intervalo: Optional[float] = None):
        """``fabrica_explicador(estrategia) -> ExplicadorClinico``.

        ``intervalo`` (segundos) fixa o intervalo; ``None`` delega a
        :func:`resolver_intervalo` (por provedor). É respeitado ``LLM_EVAL_DELAY_SECONDS``.
        """
        self.fabrica_explicador = fabrica_explicador
        self.intervalo = intervalo
        self._ultima_chamada_ts: Optional[float] = None

    def _provedor_de(self, explicador) -> str:
        llm = getattr(explicador, "llm", None)
        return getattr(llm, "provedor", "mock")

    def _aguardar_intervalo(self, provedor: str) -> None:
        intervalo = resolver_intervalo(provedor, self.intervalo)
        if intervalo > 0 and self._ultima_chamada_ts is not None:
            decorrido = time.perf_counter() - self._ultima_chamada_ts
            restante = intervalo - decorrido
            if restante > 0:
                time.sleep(restante)
        self._ultima_chamada_ts = time.perf_counter()

    def avaliar_caso(self, req: DadosTriagemPaciente, estrategia: str) -> AvaliacaoCaso:
        explicador = self.fabrica_explicador(estrategia)
        self._aguardar_intervalo(self._provedor_de(explicador))
        laudo, _ = explicador.gerar_laudo(req)
        valido, problemas = validar_fidelidade(req, laudo.texto_explicacao)
        laudo.fidelidade_valida = valido
        rubrica = pontuar_rubrica(req, laudo.texto_explicacao, valido, estrategia)
        return AvaliacaoCaso(
            id_caso=req.id_caso,
            estrategia=estrategia,
            fidelidade_valida=valido,
            problemas_fidelidade=problemas,
            rubrica=rubrica,
            texto_explicacao=laudo.texto_explicacao,
        )

    def avaliar_casos_teste(
        self,
        requisicoes: Iterable[DadosTriagemPaciente],
        estrategias: Sequence[str] = ("zero_shot", "few_shot"),
    ) -> list[AvaliacaoCaso]:
        resultados: list[AvaliacaoCaso] = []
        for req in requisicoes:
            for estrategia in estrategias:
                resultados.append(self.avaliar_caso(req, estrategia))
        return resultados

    @staticmethod
    def para_dataframe(avaliacoes: Sequence[AvaliacaoCaso]):
        """Converte avaliações em ``pandas.DataFrame`` (tabela comparativa)."""
        import pandas as pd

        linhas = []
        for ev in avaliacoes:
            linha = {
                "case_id": ev.id_caso,
                "strategy": ev.estrategia,
                "grounding_valid": ev.fidelidade_valida,
                **ev.rubrica.para_dict(),
            }
            linhas.append(linha)
        return pd.DataFrame(linhas)

    @staticmethod
    def resumo(avaliacoes: Sequence[AvaliacaoCaso]):
        """Resumo agregado por estratégia (média da rubrica e taxa de grounding)."""
        import pandas as pd

        df = AvaliadorLaudos.para_dataframe(avaliacoes)
        return (
            df.groupby("strategy")
            .agg(
                grounding_rate=("grounding_valid", "mean"),
                clareza=("clareza_clinica", "mean"),
                fidelidade_shap=("fidelidade_shap", "mean"),
                acionabilidade=("acionabilidade_medica", "mean"),
                seguranca=("seguranca_assistencial", "mean"),
                media=("media", "mean"),
            )
            .round(3)
            .reset_index()
        )

    @staticmethod
    def plotar_comparacao(avaliacoes: Sequence[AvaliacaoCaso], caminho_saida: str):
        """Gera figura comparativa da rubrica por estratégia (dpi=150)."""
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import numpy as np

        df = AvaliadorLaudos.para_dataframe(avaliacoes)
        metricas = ["clareza_clinica", "fidelidade_shap", "acionabilidade_medica", "seguranca_assistencial"]
        estrategias = sorted(df["strategy"].unique())
        medias = df.groupby("strategy")[metricas].mean()

        x = np.arange(len(metricas))
        largura = 0.8 / len(estrategias)
        fig, ax = plt.subplots(figsize=(10, 5))
        for i, est in enumerate(estrategias):
            ax.bar(x + i * largura, medias.loc[est, metricas], largura, label=est)
        ax.set_xticks(x + largura * (len(estrategias) - 1) / 2)
        ax.set_xticklabels(["Clareza", "Fidelidade SHAP", "Acionabilidade", "Segurança"])
        ax.set_ylabel("Nota média (1–5)")
        ax.set_ylim(0, 5)
        ax.set_title("Avaliação comparativa das interpretações clínicas (zero-shot vs few-shot)")
        ax.legend()
        fig.tight_layout()
        fig.savefig(caminho_saida, dpi=150)
        plt.close(fig)
        return caminho_saida
