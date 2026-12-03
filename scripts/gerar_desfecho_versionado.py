"""Regenera a tabela de desfecho de meia maratona versionada (ADR-030).

Pré-requisito: `python scripts/baixar_long_distance.py`.
Uso: python scripts/gerar_desfecho_versionado.py
"""
from __future__ import annotations

from ml.config import CAMINHO_DESFECHO_MEIA, relativo_a_raiz
from ml.experimentos.desfecho_versionado import calcular_desfecho_meia, salvar_desfecho_versionado

tabela, metadados = calcular_desfecho_meia()
salvar_desfecho_versionado(tabela, metadados)

tamanho_kb = CAMINHO_DESFECHO_MEIA.stat().st_size / 1024
print(f"{tabela.height} atletas com desfecho de 21 km ({metadados['corridas_validas']} corridas válidas)")
print(f"{relativo_a_raiz(CAMINHO_DESFECHO_MEIA)} ({tamanho_kb:.0f} KB)")
