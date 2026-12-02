"""
Tabela de desfecho de meia maratona pré-calculada e versionada (ADR-030).

O app só consome a tabela final de `montar_tabela_desfecho` (um atleta por
linha). Calculá-la exige ler e pré-processar ~1,5 M corridas da fonte externa
(~1 GB de pico de RAM); a tabela pronta tem ~400 KB. O cálculo completo
continua disponível a partir do CSV, e `scripts/gerar_desfecho_versionado.py`
regenera os arquivos.
"""

from __future__ import annotations

import json

import polars as pl

from ml import config


def calcular_desfecho_meia(max_atletas: int = config.MAX_ATLETAS_DESFECHO) -> tuple[pl.DataFrame, dict]:
    """Tabela de desfecho de 21 km a partir do CSV da fonte externa, com metadados."""
    from ml.constants import DISTANCIA_MEIA_KM
    from ml.experimentos.desfecho import montar_tabela_desfecho
    from ml.fontes import carregar_long_distance
    from ml.preprocessamento import preprocessar

    fonte = carregar_long_distance(max_atletas=max_atletas)
    df = preprocessar(fonte.df)
    tabela = montar_tabela_desfecho(df, distancia_km=DISTANCIA_MEIA_KM)
    metadados = {
        "max_atletas": max_atletas,
        "fonte": fonte.resumo(),
        "corridas_validas": df.height,
    }
    return tabela, metadados


def salvar_desfecho_versionado(tabela: pl.DataFrame, metadados: dict) -> None:
    config.CAMINHO_DESFECHO_MEIA.parent.mkdir(parents=True, exist_ok=True)
    tabela.write_parquet(config.CAMINHO_DESFECHO_MEIA, compression="zstd", compression_level=19)
    config.CAMINHO_DESFECHO_MEIA_METADADOS.write_text(
        json.dumps(metadados, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


def desfecho_versionado_disponivel(max_atletas: int = config.MAX_ATLETAS_DESFECHO) -> bool:
    return (
        max_atletas == config.MAX_ATLETAS_DESFECHO
        and config.CAMINHO_DESFECHO_MEIA.exists()
        and config.CAMINHO_DESFECHO_MEIA_METADADOS.exists()
    )


def carregar_desfecho_versionado() -> tuple[pl.DataFrame, dict]:
    tabela = pl.read_parquet(config.CAMINHO_DESFECHO_MEIA)
    metadados = json.loads(config.CAMINHO_DESFECHO_MEIA_METADADOS.read_text(encoding="utf-8"))
    return tabela, metadados
