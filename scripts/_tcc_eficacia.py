"""Script auxiliar de leitura (TCC): roda eficacia_desfecho.py (ADR-026) na CLI.

Uso: python scripts/_tcc_eficacia.py [max_atletas]
"""
from __future__ import annotations

import sys

import polars as pl

from dataset.constants import DISTANCIA_MEIA_KM
from dataset.experimentos.desfecho import montar_tabela_desfecho
from dataset.experimentos.eficacia_desfecho import (
    comparar_metas_no_desfecho,
    exemplos_atletas_aderencia,
    resumo_aderencia_desfecho,
    tabela_metas_vs_regiao,
    tempos_por_tercil,
)
from dataset.fontes import carregar_long_distance
from dataset.preprocessamento import preprocessar

pl.Config.set_tbl_rows(50)
pl.Config.set_tbl_width_chars(240)
pl.Config.set_tbl_cols(20)

max_atletas = int(sys.argv[1]) if len(sys.argv) > 1 else 8000
fonte = carregar_long_distance(max_atletas=max_atletas)
df = preprocessar(fonte.df)
print("fonte:", fonte.resumo(), "->", df.height)

tabela = montar_tabela_desfecho(df, distancia_km=DISTANCIA_MEIA_KM)
print("atletas com desfecho:", tabela.height)

print("\n=== RESUMO ADERENCIA x DESFECHO (META_CLUSTER_PADRAO) ===")
for k, v in resumo_aderencia_desfecho(tabela).items():
    print(f"  {k}: {v}")

print("\n=== TEMPOS POR TERCIL ===")
print(tempos_por_tercil(tabela))

print("\n=== COMPARACAO DE METAS ===")
print(comparar_metas_no_desfecho(tabela))

print("\n=== METAS vs REGIAO FACTIVEL ===")
print(tabela_metas_vs_regiao(tabela))

print("\n=== EXEMPLOS DE ATLETAS ===")
print(exemplos_atletas_aderencia(tabela))
