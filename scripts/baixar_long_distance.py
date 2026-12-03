"""
Baixa a fonte externa de validação (ADR-018):
Kaggle mexwell/long-distance-running-dataset — CC BY 4.0.

O endpoint público dispensa credenciais do Kaggle. São 394 MB compactados e
2,3 GB descompactados; os arquivos NÃO são versionados. Roda em Windows,
macOS e Linux (ADR-033).

Destino: $DIRETORIO_DADOS_EXTERNOS ou ~/.cache/tcc-back/dados

    python scripts/baixar_long_distance.py
"""

from __future__ import annotations

import shutil
import sys
import urllib.request
import zipfile
from pathlib import Path

from ml.fontes.long_distance import diretorio_dados

URL = "https://www.kaggle.com/api/v1/datasets/download/mexwell/long-distance-running-dataset"

# Só os arquivos de corrida; os CSVs de COVID não são usados pelos experimentos.
ARQUIVOS = (
    "run_ww_2019_d.csv",
    "run_ww_2019_w.csv",
    "run_ww_2020_d.csv",
    "run_ww_2020_w.csv",
)

BLOCO = 1024 * 1024


def _baixar(destino_zip: Path) -> None:
    requisicao = urllib.request.Request(URL, headers={"User-Agent": "tcc-back"})
    with urllib.request.urlopen(requisicao) as resposta, destino_zip.open("wb") as saida:
        total = int(resposta.headers.get("Content-Length") or 0)
        baixado = 0
        while bloco := resposta.read(BLOCO):
            saida.write(bloco)
            baixado += len(bloco)
            progresso = f" de {total / BLOCO:.0f}" if total else ""
            print(f"\r  {baixado / BLOCO:.0f}{progresso} MB", end="", flush=True)
    print()


def _extrair(arquivo_zip: Path, destino: Path) -> None:
    with zipfile.ZipFile(arquivo_zip) as zip_:
        membros = {Path(nome).name: nome for nome in zip_.namelist()}
        for arquivo in ARQUIVOS:
            if arquivo not in membros:
                raise FileNotFoundError(f"{arquivo} não está no zip baixado")
            with zip_.open(membros[arquivo]) as origem, (destino / arquivo).open("wb") as saida:
                shutil.copyfileobj(origem, saida, BLOCO)


def main() -> int:
    destino = diretorio_dados()
    destino.mkdir(parents=True, exist_ok=True)

    if all((destino / arquivo).exists() for arquivo in ARQUIVOS):
        print(f"Todos os arquivos já estão em {destino} — nada a fazer.")
        return 0

    arquivo_zip = destino / "long-distance-running.zip"
    print(f"Baixando ~394 MB para {destino} (pode levar alguns minutos)...")
    _baixar(arquivo_zip)

    print("Extraindo os arquivos de corrida...")
    _extrair(arquivo_zip, destino)
    arquivo_zip.unlink()

    print(f"\nPronto. Arquivos em {destino}:")
    for arquivo in ARQUIVOS:
        print(f"  {arquivo}  {(destino / arquivo).stat().st_size / BLOCO:.0f} MB")
    return 0


if __name__ == "__main__":
    sys.exit(main())
