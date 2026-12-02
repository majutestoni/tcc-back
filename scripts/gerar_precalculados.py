"""Regenera os resultados pré-calculados de `data/precalculado/` (ADR-032).

Rode depois de mudar código em `ml/` ou `data/raw/` (o teste
`test_precalculados_em_dia` acusa quando estiverem desatualizados).
Uso: python scripts/gerar_precalculados.py
"""
from __future__ import annotations

from ml.precalculo import gerar_todos

for nome, tamanho in gerar_todos().items():
    print(f"{nome}: {tamanho / 1024:.0f} KB")
