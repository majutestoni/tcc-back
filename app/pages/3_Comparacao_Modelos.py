import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import polars as pl
import streamlit as st

from app.shared import executar_modelos
from dataset.models.visualizacao import (
    plotar_scatter_regressao,
    tabela_metricas,
)

st.set_page_config(page_title="Comparação de Modelos", page_icon="📈", layout="wide")

st.title("📈 Comparação de Modelos")
st.markdown(
    """
    Executa os modelos de **previsão de pace e de tempo**, com métricas e
    gráficos comparativos. Portado do notebook `comparacao_modelos.ipynb`.

    A comparação dos modelos de **recomendação de treino** fica na tela
    **Validação da recomendação**.
    """
)

# Modelos exibidos nesta tela: só regressão (ADR-028).
CHAVES_REGRESSAO = ["lr_pace", "rf_pace", "rf_pace_regressor", "lr_tempo", "rf_tempo", "xbt_tempo"]

st.warning(
    """
    **As métricas desta tela usam o protocolo original** — `train_test_split`
    aleatório **por corrida**, que coloca o mesmo atleta em treino e teste e
    infla o desempenho (ADR-017). Elas são mantidas para preservar a paridade
    com o notebook.

    Para os números corrigidos (particionamento por atleta, intervalos de
    confiança e testes pareados), veja a tela **Validação da recomendação**.
    """
)

with st.spinner("Treinando modelos (cacheado após a 1ª execução)…"):
    resultados = executar_modelos()

resultados = {c: resultados[c] for c in CHAVES_REGRESSAO if c in resultados}

st.success(f"Modelos executados: {', '.join(resultados.keys())}")


def _barras_metricas(nomes, valores, titulo, cor):
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.bar(nomes, valores, color=cor)
    ax.set_title(titulo)
    ax.tick_params(axis="x", rotation=15)
    fig.tight_layout()
    return fig


def _detalhes_modelo(res):
    """Reconstrói `exibir_detalhes_modelo` em componentes Streamlit."""
    with st.expander(f"Detalhes — {res.nome}"):
        st.dataframe(
            pl.DataFrame(
                {"metrica": list(res.metricas.keys()),
                 "valor": [round(float(v), 4) for v in res.metricas.values()]}
            ).to_pandas(),
            width="stretch",
            hide_index=True,
        )
        if "coeficientes" in res.detalhes:
            st.markdown("**Coeficientes**")
            st.json(res.detalhes["coeficientes"])
            st.caption(f"Intercepto: {res.detalhes.get('intercepto')}")
        if "importancias" in res.detalhes:
            imp = res.detalhes["importancias"]
            st.markdown("**Importâncias das features**")
            st.dataframe(
                pl.DataFrame({"feature": list(imp.keys()),
                              "importancia": [round(float(v), 4) for v in imp.values()]})
                .sort("importancia", descending=True)
                .to_pandas(),
                width="stretch",
                hide_index=True,
            )
        if "previsao_exemplo" in res.detalhes:
            st.caption(f"Previsão exemplo: {res.detalhes['previsao_exemplo']}")


# --- Tabela comparativa -----------------------------------------------------
st.header("Tabela comparativa geral")
st.dataframe(tabela_metricas(list(resultados.values())).to_pandas(), width="stretch", hide_index=True)


# --- Regressões (pace e tempo) ----------------------------------------------
def secao_regressao(chaves, titulo, xlabel, ylabel):
    st.header(titulo)
    modelos = [resultados[c] for c in chaves]

    fig, axes = plt.subplots(1, len(modelos), figsize=(5 * len(modelos), 5))
    if len(modelos) == 1:
        axes = [axes]
    for ax, res in zip(axes, modelos):
        plotar_scatter_regressao(res, xlabel, ylabel, ax=ax)
    fig.suptitle(titulo, fontsize=14)
    fig.tight_layout()
    st.pyplot(fig)

    nomes = [r.nome for r in modelos]
    col1, col2 = st.columns(2)
    with col1:
        st.pyplot(_barras_metricas(nomes, [r.metricas.get("mae", 0) for r in modelos], "MAE (menor = melhor)", "steelblue"))
    with col2:
        st.pyplot(_barras_metricas(nomes, [r.metricas.get("r2", 0) for r in modelos], "R² (maior = melhor)", "coral"))

    for res in modelos:
        _detalhes_modelo(res)


secao_regressao(
    ["lr_pace", "rf_pace", "rf_pace_regressor"],
    "Previsão de Pace", "Pace real (min/km)", "Pace previsto (min/km)",
)
secao_regressao(
    ["lr_tempo", "rf_tempo", "xbt_tempo"],
    "Previsão de Tempo", "Tempo real (s)", "Tempo previsto (s)",
)

# --- Resumo -----------------------------------------------------------------
st.header("Resumo — melhor modelo por categoria")
linhas = []
for categoria, chave_metrica, menor_melhor in [
    ("pace", "mae", True), ("tempo", "mae", True),
]:
    grupo = [r for r in resultados.values() if r.categoria == categoria and chave_metrica in r.metricas]
    if not grupo:
        continue
    melhor = min(grupo, key=lambda r: r.metricas[chave_metrica])
    linhas.append({
        "categoria": categoria,
        "melhor_modelo": melhor.nome,
        chave_metrica: round(melhor.metricas[chave_metrica], 4),
    })
st.dataframe(pl.DataFrame(linhas).to_pandas(), width="stretch", hide_index=True)
