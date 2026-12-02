"""
Caminhos do projeto, resolvidos a partir da raiz do repositório.

Independem do diretório de onde o comando é executado (app, notebooks, CLI, testes).
"""

from __future__ import annotations

from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]

DIRETORIO_DADOS = RAIZ / "data"
CAMINHO_STRAVA_KAGGLE = DIRETORIO_DADOS / "raw" / "strava_kaggle.csv"

MAX_ATLETAS_DESFECHO = 12000
CAMINHO_DESFECHO_MEIA = DIRETORIO_DADOS / "external" / "desfecho_meia_12k.parquet"
CAMINHO_DESFECHO_MEIA_METADADOS = DIRETORIO_DADOS / "external" / "desfecho_meia_12k.json"

DIRETORIO_SAIDA = DIRETORIO_DADOS / "output"
CAMINHO_ATLETAS = DIRETORIO_SAIDA / "atletas.csv"
CAMINHO_RECOMENDACOES = DIRETORIO_SAIDA / "recomendacoes.csv"


def relativo_a_raiz(caminho: Path | str) -> str:
    """Caminho legível para exibir na interface (ex.: `data/output/atletas.csv`)."""
    caminho = Path(caminho).resolve()
    try:
        return caminho.relative_to(RAIZ).as_posix()
    except ValueError:
        return str(caminho)
