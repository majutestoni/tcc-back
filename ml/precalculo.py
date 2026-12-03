"""
Resultados pesados pré-calculados e versionados (ADR-032).

Os cálculos são determinísticos (`SEED`), então rodá-los uma vez e guardar a
saída dá exatamente os mesmos números que rodá-los no servidor, sem o custo de
memória e tempo a cada reinício. Cada resultado fica em
`data/precalculado/<nome>.pkl.xz`; o manifesto guarda a impressão digital do
código de `ml/` e dos dados de entrada. Se ela não bater (código ou dados
mudaram sem regenerar), o resultado salvo é ignorado e o cálculo roda ao vivo.

Regenerar: `python scripts/gerar_precalculados.py`.
"""

from __future__ import annotations

import hashlib
import json
import lzma
import os
import pickle
from collections.abc import Callable
from importlib.metadata import version
from pathlib import Path

import polars as pl

from ml import config

DIRETORIO = config.DIRETORIO_DADOS / "precalculado"
MANIFESTO = DIRETORIO / "manifesto.json"
PACOTES_REGISTRADOS = ("polars", "numpy", "scikit-learn", "xgboost", "scipy")


def _carregar_df() -> pl.DataFrame:
    from ml.preprocessamento import preprocessar

    return preprocessar(pl.read_csv(config.CAMINHO_STRAVA_KAGGLE, separator=";"))


def calcular_modelos_regressao() -> dict:
    """Modelos da tela Comparação de Modelos (ADR-015/028)."""
    from ml.models.previsao_pace.linear_regression import treina_linear_regression
    from ml.models.previsao_pace.random_forest import treina_random_forest
    from ml.models.previsao_tempo.random_forest import treina_random_tempo
    from ml.models.previsao_tempo.regressao_linear import treina_regressao_tempo
    from ml.models.previsao_tempo.xgboost_tempo import treina_xgboost_tempo
    from ml.models.previsao_treino.model import treina_modelo
    from ml.models.previsao_treino.random_forest import treina_rf_recomendacao

    df = _carregar_df()
    return {
        "lr_pace": treina_linear_regression(df, plotar=False, verbose=False),
        "rf_pace": treina_random_forest(df, plotar=False, verbose=False),
        "lr_tempo": treina_regressao_tempo(df, plotar=False, verbose=False),
        "rf_tempo": treina_random_tempo(df, plotar=False, verbose=False),
        "xbt_tempo": treina_xgboost_tempo(df, plotar=False, verbose=False),
        "regras": treina_modelo(df, plotar=False, verbose=False),
        "rf_treino": treina_rf_recomendacao(df, plotar=False, verbose=False),
    }


def calcular_protocolo() -> dict:
    """Os 8 modelos sob particionamento agrupado por atleta (ADR-017)."""
    from ml.avaliacao.comparacao import (
        avaliar_todos,
        comparar_por_categoria,
        tabela_comparacoes,
        tabela_comparativa,
    )

    resultados = avaliar_todos(_carregar_df(), verbose=False)
    return {
        "comparativa": tabela_comparativa(resultados),
        "pareados": tabela_comparacoes(comparar_por_categoria(resultados)),
        "ressalvas": {r.nome: r.observacao for r in resultados if r.observacao},
        "protocolo": resultados[0].protocolo if resultados else "—",
    }


CALCULOS: dict[str, Callable[[], dict]] = {
    "modelos_regressao": calcular_modelos_regressao,
    "protocolo": calcular_protocolo,
}


def _arquivos_de_entrada() -> list[Path]:
    codigo = sorted((config.RAIZ / "ml").rglob("*.py"))
    return [*codigo, config.CAMINHO_STRAVA_KAGGLE]


def impressao_digital() -> str:
    """Hash do código de `ml/` e dos dados de entrada (fins de linha normalizados)."""
    h = hashlib.sha256()
    for arquivo in _arquivos_de_entrada():
        h.update(arquivo.relative_to(config.RAIZ).as_posix().encode())
        h.update(arquivo.read_bytes().replace(b"\r\n", b"\n"))
    return h.hexdigest()


def _caminho(nome: str) -> Path:
    return DIRETORIO / f"{nome}.pkl.xz"


def _manifesto() -> dict:
    if not MANIFESTO.exists():
        return {}
    return json.loads(MANIFESTO.read_text(encoding="utf-8"))


def precalculado_valido(nome: str) -> bool:
    manifesto = _manifesto()
    return (
        _caminho(nome).exists()
        and manifesto.get("impressao_digital") == impressao_digital()
        and nome in manifesto.get("resultados", [])
    )


def obter(nome: str) -> dict:
    """Resultado salvo, se estiver em dia com o código; senão, calcula ao vivo."""
    if precalculado_valido(nome):
        with lzma.open(_caminho(nome), "rb") as arquivo:
            return pickle.load(arquivo)
    return CALCULOS[nome]()


def _gravar(caminho: Path, conteudo: bytes) -> None:
    """Grava de uma vez e troca no fim: pastas sincronizadas (OneDrive) travam escritas em partes."""
    temporario = caminho.with_suffix(caminho.suffix + ".tmp")
    temporario.write_bytes(conteudo)
    os.replace(temporario, caminho)


def gerar_todos() -> dict[str, int]:
    DIRETORIO.mkdir(parents=True, exist_ok=True)
    tamanhos = {}
    for nome, calcular in CALCULOS.items():
        dados = pickle.dumps(calcular(), protocol=pickle.HIGHEST_PROTOCOL)
        _gravar(_caminho(nome), lzma.compress(dados, preset=9))
        tamanhos[nome] = _caminho(nome).stat().st_size
    manifesto = {
        "impressao_digital": impressao_digital(),
        "resultados": sorted(CALCULOS),
        "pacotes": {p: version(p) for p in PACOTES_REGISTRADOS},
    }
    _gravar(MANIFESTO, (json.dumps(manifesto, indent=2) + "\n").encode("utf-8"))
    return tamanhos
