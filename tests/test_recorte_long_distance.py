from pathlib import Path

import polars as pl

from ml import config
from ml.constants import COL_ATHLETE, COL_DISTANCE
from ml.fontes import COLUNAS_CANONICAS, carregar_long_distance
from ml.fontes.long_distance import COLUNAS_EXTRA, recorte_cobre


def test_recorte_versionado_tem_schema_canonico_e_respeita_limite():
    df = pl.read_parquet(config.CAMINHO_RECORTE_LONG_DISTANCE)

    assert set(COLUNAS_CANONICAS) | set(COLUNAS_EXTRA) <= set(df.columns)
    assert df[COL_ATHLETE].max() < config.MAX_ATLETAS_RECORTE
    assert (df[COL_DISTANCE] > 0).all()


def test_recorte_so_cobre_o_pedido_que_contem():
    assert recorte_cobre(2019, "d", config.MAX_ATLETAS_RECORTE)
    assert recorte_cobre(2019, "d", 500)
    assert not recorte_cobre(2019, "d", None)
    assert not recorte_cobre(2019, "d", config.MAX_ATLETAS_RECORTE + 1)
    assert not recorte_cobre(2020, "d", 500)
    assert not recorte_cobre(2019, "w", 500)


def test_carregar_usa_recorte_sem_csv_e_filtra_atletas(monkeypatch):
    monkeypatch.setenv("DIRETORIO_DADOS_EXTERNOS", "/caminho/que/nao/existe")

    fonte = carregar_long_distance(max_atletas=50, manter_extras=False)

    assert fonte.df[COL_ATHLETE].max() < 50
    assert not set(COLUNAS_EXTRA) & set(fonte.df.columns)
    assert fonte.tem_fc is False


def test_recorte_ausente_volta_para_o_csv(monkeypatch):
    monkeypatch.setattr(config, "CAMINHO_RECORTE_LONG_DISTANCE", Path("/nao/existe.parquet"))

    assert not recorte_cobre(2019, "d", 500)
