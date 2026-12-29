"""Testes dos operadores genéticos: genes, elitismo, cruzamento e mutação."""

from __future__ import annotations

import random

import pytest

from src.ga.chromosome import (
    EspecificacaoGene,
    Gene,
    criar_espaco_busca,
    espacos_busca_por_modelo,
)
from src.ga.operators import (
    aplicar_mutacao,
    aplicar_mutacao_decrescente,
    cruzar,
    selecionar_elite,
    selecionar_por_torneio,
)


# --------------------------------------------------------------------------- #
# Genes / limites
# --------------------------------------------------------------------------- #
def test_especificacao_gene_valida_tipos():
    with pytest.raises(ValueError):
        EspecificacaoGene("x", "booleano", (0, 1))
    with pytest.raises(ValueError):
        EspecificacaoGene("x", "float", (10, 1))  # minimo > maximo
    with pytest.raises(ValueError):
        EspecificacaoGene("x", "float", (-1, 1), escala_log=True)  # log exige minimo > 0
    with pytest.raises(ValueError):
        EspecificacaoGene("x", "categorical", ())


def test_gene_float_respeita_limites_e_limitar():
    especificacao = EspecificacaoGene("C", "float", (0.1, 10.0))
    g = Gene(especificacao, valor=100.0)
    assert g.valor == 10.0  # limitar no construtor
    g.definir_valor(-5.0)
    assert g.valor == 0.1


def test_gene_int_retorna_int():
    especificacao = EspecificacaoGene("n", "int", (1, 20))
    g = Gene(especificacao, valor=7.6)
    assert isinstance(g.valor, int)
    assert 1 <= g.valor <= 20


def test_gene_categorical_amostra_das_escolhas():
    especificacao = EspecificacaoGene("weights", "categorical", ("uniform", "distance"))
    g = Gene(especificacao)
    assert g.valor in ("uniform", "distance")
    g.definir_valor("invalido")
    assert g.valor == "uniform"  # fallback para primeira escolha válida


def test_gene_escala_log_dentro_dos_limites():
    especificacao = EspecificacaoGene("C", "float", (0.001, 100.0), escala_log=True)
    rng = random.Random(0)
    for _ in range(200):
        g = Gene(especificacao)
        g.definir_valor(g.amostrar(rng))
        assert 0.001 <= g.valor <= 100.0


def test_criar_espaco_busca_para_todos_modelos():
    for modelo, especificacoes in espacos_busca_por_modelo().items():
        genes = criar_espaco_busca(especificacoes, random.Random(1))
        assert len(genes) == len(especificacoes)
        assert all(isinstance(g, Gene) for g in genes)


# --------------------------------------------------------------------------- #
# Seleção
# --------------------------------------------------------------------------- #
def test_selecao_por_torneio_escolhe_melhor():
    rng = random.Random(0)
    especificacoes = [EspecificacaoGene("C", "float", (0.1, 10.0))]
    populacao = []
    for aptidao in [0.1, 0.5, 0.9]:
        genes = criar_espaco_busca(especificacoes, rng)
        populacao.append((genes, aptidao))
    # Com k == tamanho da população, sempre vence o de maior aptidão.
    vencedor = selecionar_por_torneio(populacao, tamanho_torneio=3, rng=rng)
    assert vencedor is populacao[2][0]


def test_selecionar_elite_retorna_copias():
    especificacoes = [EspecificacaoGene("C", "float", (0.1, 10.0))]
    rng = random.Random(0)
    populacao = [(criar_espaco_busca(especificacoes, rng), f) for f in [0.2, 0.8, 0.4]]
    elite = selecionar_elite(populacao, quantidade_elite=1)
    assert len(elite) == 1
    assert elite[0] is not populacao[1][0]  # é cópia


# --------------------------------------------------------------------------- #
# Cruzamento
# --------------------------------------------------------------------------- #
def test_cruzar_gera_dois_filhos_validos():
    rng = random.Random(0)
    especificacoes = espacos_busca_por_modelo()["Random Forest"]
    a = criar_espaco_busca(especificacoes, rng)
    b = criar_espaco_busca(especificacoes, rng)
    fa, fb = cruzar(a, b, taxa_cruzamento=1.0, rng=rng)
    assert len(fa) == len(a) and len(fb) == len(b)
    for gene_a, gene_b, especificacao in zip(fa, fb, especificacoes):
        assert gene_a.especificacao is especificacao
        if especificacao.tipo_gene == "categorical":
            assert gene_a.valor in especificacao.limites_ou_escolhas
        else:
            minimo, maximo = especificacao.limites_ou_escolhas
            assert minimo <= gene_a.valor <= maximo
            assert minimo <= gene_b.valor <= maximo


def test_cruzar_taxa_zero_mantem_pais():
    rng = random.Random(0)
    especificacoes = [EspecificacaoGene("C", "float", (0.1, 10.0))]
    a = criar_espaco_busca(especificacoes, rng)
    b = criar_espaco_busca(especificacoes, rng)
    fa, fb = cruzar(a, b, taxa_cruzamento=0.0, rng=rng)
    assert fa[0].valor == a[0].valor
    assert fb[0].valor == b[0].valor


# --------------------------------------------------------------------------- #
# Mutação
# --------------------------------------------------------------------------- #
def test_mutacao_respeita_limites():
    rng = random.Random(0)
    especificacoes = espacos_busca_por_modelo()["SVM (RBF)"]
    genes = criar_espaco_busca(especificacoes, rng)
    for _ in range(100):
        mutado = aplicar_mutacao(genes, taxa_mutacao=1.0, rng=rng)
        for g, especificacao in zip(mutado, especificacoes):
            minimo, maximo = especificacao.limites_ou_escolhas
            assert minimo <= g.valor <= maximo


def test_mutacao_categorical_reamostra_valor_valido():
    rng = random.Random(0)
    especificacoes = [EspecificacaoGene("weights", "categorical", ("uniform", "distance"))]
    genes = criar_espaco_busca(especificacoes, rng)
    for _ in range(50):
        mutado = aplicar_mutacao(genes, taxa_mutacao=1.0, rng=rng)
        assert mutado[0].valor in ("uniform", "distance")


def test_mutacao_decrescente_mantem_limites():
    rng = random.Random(0)
    especificacoes = [EspecificacaoGene("C", "float", (0.1, 10.0))]
    genes = criar_espaco_busca(especificacoes, rng)
    m = aplicar_mutacao_decrescente(genes, geracao=9, total_geracoes=10,
                                    mutacao_inicial=0.25, mutacao_final=0.05, rng=rng)
    assert 0.1 <= m[0].valor <= 10.0


def test_mutacao_taxa_zero_nao_altera():
    rng = random.Random(0)
    especificacoes = [EspecificacaoGene("C", "float", (0.1, 10.0))]
    genes = criar_espaco_busca(especificacoes, rng)
    original = genes[0].valor
    mutado = aplicar_mutacao(genes, taxa_mutacao=0.0, rng=rng)
    assert mutado[0].valor == original
