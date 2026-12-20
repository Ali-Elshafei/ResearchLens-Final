param([int]$Port = 8501, [switch]$WarmModels)
$ErrorActionPreference = 'Stop'
. "$PSScriptRoot\scripts\environment.ps1"
Set-Location $ProjectRoot
if ($WarmModels) {
    & $NlpPython -m scripts.serve --port $Port --warm
} else {
    & $NlpPython -m scripts.serve --port $Port
}
