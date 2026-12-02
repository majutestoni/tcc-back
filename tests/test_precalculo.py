from ml import precalculo


def test_precalculados_em_dia():
    """Falha quando `ml/` ou `data/raw/` mudam sem rodar `scripts/gerar_precalculados.py`."""
    for nome in precalculo.CALCULOS:
        assert precalculo.precalculado_valido(nome), (
            f"resultado pré-calculado '{nome}' desatualizado: "
            "rode `python scripts/gerar_precalculados.py`"
        )


def test_impressao_digital_diferente_invalida_o_salvo(monkeypatch):
    monkeypatch.setattr(precalculo, "impressao_digital", lambda: "outra")

    assert not any(precalculo.precalculado_valido(nome) for nome in precalculo.CALCULOS)


def test_resultados_salvos_tem_o_formato_que_as_telas_usam():
    protocolo = precalculo.obter("protocolo")
    modelos = precalculo.obter("modelos_regressao")

    assert {"comparativa", "pareados", "ressalvas", "protocolo"} <= protocolo.keys()
    assert protocolo["comparativa"].height > 0
    assert {"lr_pace", "rf_pace", "lr_tempo", "rf_tempo", "xbt_tempo"} <= modelos.keys()
    assert all(modelos[k].metricas for k in ("lr_pace", "rf_pace", "xbt_tempo"))
