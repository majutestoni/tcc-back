from pathlib import Path

from ml import config
from ml.constants import COL_ATHLETE, COL_TEMPO_PROVA
from ml.experimentos.desfecho_versionado import (
    carregar_desfecho_versionado,
    desfecho_versionado_disponivel,
)


def test_tabela_versionada_tem_um_atleta_por_linha_e_metadados_coerentes():
    tabela, metadados = carregar_desfecho_versionado()

    assert tabela.height > 0
    assert tabela[COL_ATHLETE].n_unique() == tabela.height
    assert tabela[COL_ATHLETE].max() < config.MAX_ATLETAS_DESFECHO
    assert (tabela[COL_TEMPO_PROVA] > 0).all()
    assert metadados["max_atletas"] == config.MAX_ATLETAS_DESFECHO
    assert metadados["corridas_validas"] <= metadados["fonte"]["corridas"]


def test_versionado_so_vale_para_o_limite_com_que_foi_gerado():
    assert desfecho_versionado_disponivel(config.MAX_ATLETAS_DESFECHO)
    assert not desfecho_versionado_disponivel(8000)


def test_sem_arquivo_versionado_nao_esta_disponivel(monkeypatch):
    monkeypatch.setattr(config, "CAMINHO_DESFECHO_MEIA", Path("/nao/existe.parquet"))

    assert not desfecho_versionado_disponivel()
