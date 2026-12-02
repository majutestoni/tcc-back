"""Gera o recorte versionado da fonte externa (ADR-030) a partir do CSV completo.

Pré-requisito: `bash scripts/baixar_long_distance.sh`.
Uso: python scripts/gerar_recorte_long_distance.py
"""
from __future__ import annotations

import polars as pl

from ml.config import CAMINHO_RECORTE_LONG_DISTANCE, MAX_ATLETAS_RECORTE, relativo_a_raiz
from ml.constants import COL_ATHLETE
from ml.fontes.long_distance import scan_long_distance

df = (
    scan_long_distance(2019, "d", manter_extras=True)
    .filter(pl.col(COL_ATHLETE) < MAX_ATLETAS_RECORTE)
    .collect()
)

CAMINHO_RECORTE_LONG_DISTANCE.parent.mkdir(parents=True, exist_ok=True)
df.write_parquet(CAMINHO_RECORTE_LONG_DISTANCE, compression="zstd", compression_level=19)

tamanho_mb = CAMINHO_RECORTE_LONG_DISTANCE.stat().st_size / 1e6
print(f"{df.height} corridas de {df[COL_ATHLETE].n_unique()} atletas")
print(f"{relativo_a_raiz(CAMINHO_RECORTE_LONG_DISTANCE)} ({tamanho_mb:.1f} MB)")
