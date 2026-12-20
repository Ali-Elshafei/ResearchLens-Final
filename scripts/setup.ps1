$ErrorActionPreference = 'Stop'
Set-Location (Split-Path $PSScriptRoot -Parent)
if (!(Test-Path '.envs/run/Scripts/python.exe')) {
    py -3.11 -m venv .envs/run
    if ($LASTEXITCODE) { throw 'Install Python 3.11 with the Windows launcher.' }
}
. "$PSScriptRoot\environment.ps1"
& $NlpPython -m pip install -r requirements.txt
if ($LASTEXITCODE) { throw 'Dependency installation failed.' }
& $NlpPython -m scripts.prepare
if ($LASTEXITCODE) { throw 'Dataset/model preparation failed.' }
