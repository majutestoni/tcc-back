# Setup + execução do app (Windows PowerShell).
# Uso:  powershell -ExecutionPolicy Bypass -File .\run.ps1
$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot

function Invoke-Checked {
    param([string]$Descricao, [scriptblock]$Comando)
    & $Comando
    if ($LASTEXITCODE -ne 0) { throw "Falhou: $Descricao (código $LASTEXITCODE)" }
}

function Test-Python {
    param([string[]]$Comando)
    $Exe = $Comando[0]
    $Resto = @($Comando | Select-Object -Skip 1)
    try {
        & $Exe @Resto -c "import sys; sys.exit(0 if sys.version_info >= (3, 11) else 1)" 2>&1 | Out-Null
        return $LASTEXITCODE -eq 0
    } catch {
        return $false
    }
}

function Find-Python {
    if (Get-Command py -ErrorAction SilentlyContinue) {
        foreach ($versao in "3.13", "3.12", "3.11") {
            if (Test-Python @("py", "-$versao")) { return @("py", "-$versao") }
        }
    }
    if ((Get-Command python -ErrorAction SilentlyContinue) -and (Test-Python @("python"))) {
        return @("python")
    }
    throw "Python 3.11+ não encontrado. Instale o Python 3.13 em https://www.python.org/downloads/ (marque 'Add python.exe to PATH')."
}

$VenvPython = ".\.venv\Scripts\python.exe"

if ((Test-Path .venv) -and -not (Test-Path $VenvPython)) {
    Write-Host "Ambiente virtual incompleto; recriando..."
    Remove-Item -Recurse -Force .venv
}

if (-not (Test-Path .venv)) {
    $Python = @(Find-Python)
    Write-Host "Criando ambiente virtual com $($Python -join ' ')..."
    $Exe = $Python[0]
    $Resto = @($Python | Select-Object -Skip 1)
    Invoke-Checked "criar .venv" { & $Exe @Resto -m venv .venv }
}

& $VenvPython --version

Write-Host "Instalando dependências..."
Invoke-Checked "atualizar pip" { & $VenvPython -m pip install --upgrade pip --quiet }
Invoke-Checked "instalar dependências" { & $VenvPython -m pip install -r requirements.txt }

if (-not (Test-Path .env)) {
    Copy-Item .env.example .env
    Write-Host "Arquivo .env criado. Preencha GEMINI_API_KEY para usar a recomendação via Gemini."
}

Write-Host "Subindo o Streamlit em http://localhost:8501 ..."
Invoke-Checked "streamlit" { & $VenvPython -m streamlit run app/Home.py }
