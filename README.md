# Análise e recomendação de treinos para corredores amadores

[![Testes](https://github.com/majutestoni/tcc-back/actions/workflows/tests.yml/badge.svg)](https://github.com/majutestoni/tcc-back/actions/workflows/tests.yml)
![Python](https://img.shields.io/badge/python-3.11%2B-blue)
[![Licença: MIT](https://img.shields.io/badge/licen%C3%A7a-MIT-green)](LICENSE)
[![Abrir no Streamlit](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://tcc-maju.streamlit.app/)

Serviço de Machine Learning do meu Trabalho de Conclusão de Curso (FURB). A partir do histórico de corridas exportado do Strava, o sistema limpa os dados, classifica cada treino, agrupa os corredores por perfil com KMeans, recomenda o próximo treino e **mede se essa recomendação se associa a um desempenho melhor em prova**.

**Demo:** [tcc-maju.streamlit.app](https://tcc-maju.streamlit.app/)

![Tela de validação da recomendação](docs/figuras/app/validacao.png)

---

## Principal resultado

Em uma base independente de **6.821 atletas** com prova de ~21 km, quem treinou mais perto da distribuição de treinos recomendada para o seu perfil completou a meia maratona em **99 min** (mediana), contra **105 min** de quem ficou mais longe: cerca de **6 minutos** a favor da aderência. O histórico de treino explica cerca de **62%** da variação no tempo de prova.

Isso é associação, não causalidade. A metodologia, os testes estatísticos e as limitações estão em [docs/GUIA-EXPERIMENTOS.md](docs/GUIA-EXPERIMENTOS.md).

---

## Como funciona

```text
Coleta (CSV Strava/Kaggle)
  → Limpeza e engenharia de features (pace, FC, tipo de treino relativo ao atleta)
  → Categorização (perfil por regras + KMeans por gênero)
  → Recomendação do próximo treino (déficit em relação à meta do cluster)
     └─ opcional: justificativa em linguagem natural via Gemini
  → Validação (aderência à meta × tempo de meia maratona em base externa)
```

- **Avaliação por atleta:** modelos validados com `GroupKFold`, para que o mesmo atleta nunca apareça em treino e teste ao mesmo tempo. Métricas com intervalo de confiança por bootstrap e comparações com Wilcoxon pareado e correção de Holm.
- **Regras explicáveis:** a recomendação é determinística e auditável; o LLM só redige a justificativa sobre features já calculadas.
- **Decisões registradas:** cada escolha de arquitetura tem uma entrada em [docs/ADR.md](docs/ADR.md).

| Categorização de corredores | Recomendação de treino |
|---|---|
| ![Categorização](docs/figuras/app/categorizacao.png) | ![Recomendação](docs/figuras/app/recomendacao.png) |

---

## Tecnologias

Python · Polars · scikit-learn · XGBoost · SciPy · Matplotlib · Streamlit · Google Gemini (`google-genai`) · pytest · GitHub Actions

---

## Como rodar

Pré-requisito: Python 3.11 ou superior (testado com 3.13 no macOS, Linux e Windows).

**Em um comando** (cria o ambiente virtual, instala as dependências e abre o app em `http://localhost:8501`):

```bash
bash run.sh                                          # macOS / Linux
powershell -ExecutionPolicy Bypass -File .\run.ps1   # Windows
```

**Manualmente:**

```bash
python3 -m venv .venv
source .venv/bin/activate          # Windows: .\.venv\Scripts\Activate.ps1
pip install -r requirements-dev.txt
cp .env.example .env               # opcional: preencha GEMINI_API_KEY
streamlit run app/Home.py
```

### No Windows

1. Instale o [Python 3.13](https://www.python.org/downloads/) marcando **Add python.exe to PATH**, e o [Git](https://git-scm.com/download/win).
2. Clone fora do OneDrive, num caminho curto. Pastas sincronizadas e caminhos longos (mais de 260 caracteres) quebram a instalação de pacotes.
   ```powershell
   cd C:\
   git clone https://github.com/majutestoni/tcc-back.git
   cd tcc-back
   powershell -ExecutionPolicy Bypass -File .\run.ps1
   ```
3. O `-ExecutionPolicy Bypass` libera só este script; sem ele, o Windows bloqueia `.ps1` baixados. O script escolhe o Python 3.13 pelo launcher `py`, cria o `.venv` e abre o app.

Se você já tinha um clone de antes de 2 de dezembro de 2026, o histórico do repositório foi reescrito e `git pull` não funciona. Apague a pasta e clone de novo, ou rode `git fetch origin` e `git reset --hard origin/main` (descarta alterações locais). Depois apague a pasta `.venv` e a pasta `.streamlit\cache`, se existirem, e rode o `run.ps1` outra vez.

A recomendação via Gemini é opcional e exige uma chave da [Gemini API](https://aistudio.google.com/apikey) no `.env`. Todo o resto funciona sem ela.

### Comandos úteis

| Objetivo | Comando |
|---|---|
| Testes | `pytest` |
| Regenerar resultados pré-calculados (após mudar `ml/`) | `python scripts/gerar_precalculados.py` |
| Pipeline pela linha de comando | `python -m ml.models.model_main` |
| Experimentos do TCC | `python -m ml.experimentos tudo` (ou `protocolo`, `baselines`, `desfecho`, `meta`) |
| Recomendação via Gemini | `python -m gemini.recomendacao <athlete_id>` |
| Baixar a base externa completa (~2,3 GB, só para a CLI) | `python scripts/baixar_long_distance.py` |
| Notebooks | `jupyter notebook notebooks/` |

No Windows, rode esses comandos com o Python do ambiente virtual, por exemplo `.\.venv\Scripts\python.exe -m pytest` ou `.\.venv\Scripts\python.exe -m ml.experimentos tudo`. Para ativar o `.venv` com `Activate.ps1`, libere scripts uma vez com `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`. A base completa vai para `%USERPROFILE%\.cache\tcc-back\dados`; para outro lugar, defina `DIRETORIO_DADOS_EXTERNOS`.

A tela de Validação usa a tabela de desfecho pré-calculada em `data/external/` (~370 KB), então funciona sem download. A base completa só é necessária para rodar a CLI de experimentos. Se o app mostrar números antigos depois de mudar o código, apague `.streamlit/cache/`.

---

## Deploy (Streamlit Community Cloud)

O repositório já está pronto para o [Streamlit Community Cloud](https://share.streamlit.io): dependências em `requirements.txt`, configuração em `.streamlit/config.toml` e dados versionados, inclusive os da validação. Os resultados mais pesados (protocolo dos 8 modelos e modelos de regressão) ficam pré-calculados em `data/precalculado/`: com todas as telas abertas, o app usa cerca de 0,55 GB de RAM e cada tela abre em poucos segundos.

1. Em [share.streamlit.io](https://share.streamlit.io), entre com o GitHub e clique em **Create app**.
2. Repositório `majutestoni/tcc-back`, branch `main`, arquivo principal `app/Home.py`.
3. Em **Advanced settings**, escolha **Python 3.13** e, para habilitar o Gemini, cole em **Secrets**:
   ```toml
   GEMINI_API_KEY = "sua-chave"
   ```
4. Clique em **Deploy**. Cada push na `main` atualiza o app.

O histórico de recomendações gravado no servidor é temporário: volta ao estado do repositório a cada reinício.

---

## Estrutura do repositório

```text
.
├── app/                  # Demo em Streamlit (Home.py + uma página por tela)
├── ml/                   # Núcleo de dados e Machine Learning
│   ├── config.py         #   caminhos do projeto
│   ├── constants.py      #   nomes de colunas e limiares (fonte única)
│   ├── preprocessamento.py
│   ├── categorizar/      #   perfil por regras, KMeans, validação de clusters
│   ├── models/           #   modelos de pace/tempo e recomendação de treino
│   ├── fontes/           #   adaptadores das bases (Strava/Kaggle e externa)
│   ├── avaliacao/        #   protocolo por atleta, IC, testes estatísticos
│   └── experimentos/     #   baselines, ablação, desfecho, meta aprendida
├── gemini/               # Recomendação via LLM (features, prompt, saída estruturada)
├── data/
│   ├── raw/              #   base primária (Strava/Kaggle)
│   ├── external/         #   tabela de desfecho pré-calculada (validação)
│   ├── precalculado/     #   resultados do protocolo e dos modelos (ADR-032)
│   └── output/           #   planilhas geradas pela demo
├── notebooks/            # Exploração em Jupyter
├── tests/                # pytest
├── scripts/              # Download da base externa e utilitários
└── docs/                 # ADRs, fluxo, guia dos experimentos e figuras
```

---

## Documentação

| Documento | Conteúdo |
|---|---|
| [docs/FLUXO.md](docs/FLUXO.md) | O pipeline de ponta a ponta e o porquê de cada etapa |
| [docs/GUIA-EXPERIMENTOS.md](docs/GUIA-EXPERIMENTOS.md) | Os experimentos e as conclusões em linguagem simples |
| [docs/ADR.md](docs/ADR.md) | Registro das decisões de arquitetura |
| [docs/SPEC-BACKEND-ORQUESTRADOR.md](docs/SPEC-BACKEND-ORQUESTRADOR.md) | Integração planejada com Strava, backend e frontend |

---

## Dados

- **Base primária:** [running-races-strava](https://www.kaggle.com/datasets/olegoaer/running-races-strava) (Kaggle), versionada em `data/raw/strava_kaggle.csv`.
- **Base de validação:** [long-distance-running-dataset](https://www.kaggle.com/datasets/mexwell/long-distance-running-dataset) (Kaggle, CC BY 4.0). A tabela de desfecho usada pela validação (2019, registros diários, atletas com ID < 12.000) está em `data/external/` e pode ser regenerada com `python scripts/gerar_desfecho_versionado.py`.

## Licença

[MIT](LICENSE)
