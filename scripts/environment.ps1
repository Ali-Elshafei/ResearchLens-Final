$ProjectRoot = Split-Path $PSScriptRoot -Parent
$env:HF_HOME = Join-Path $ProjectRoot 'cache\huggingface'
$env:HF_HUB_CACHE = Join-Path $env:HF_HOME 'hub'
$env:HF_DATASETS_CACHE = Join-Path $ProjectRoot 'cache\datasets'
$env:TORCH_HOME = Join-Path $ProjectRoot 'cache\torch'
$env:PIP_CACHE_DIR = Join-Path $ProjectRoot 'cache\pip'
$env:TEMP = Join-Path $ProjectRoot 'cache\tmp'
$env:TMP = $env:TEMP
$env:HF_HUB_DISABLE_SYMLINKS_WARNING = '1'
$env:HF_HUB_DISABLE_XET = '1'
$env:PYTHONUTF8 = '1'
$env:OMP_NUM_THREADS = '4'
$env:MKL_NUM_THREADS = '4'
$env:OPENBLAS_NUM_THREADS = '4'
$env:PYTHONPATH = $ProjectRoot
$env:MPLCONFIGDIR = Join-Path $ProjectRoot 'cache\matplotlib'
$env:IPYTHONDIR = Join-Path $ProjectRoot 'cache\ipython'
$env:JUPYTER_CONFIG_DIR = Join-Path $ProjectRoot 'cache\jupyter\config'
$env:JUPYTER_RUNTIME_DIR = Join-Path $ProjectRoot 'cache\jupyter\runtime'
$env:JUPYTER_DATA_DIR = Join-Path $ProjectRoot 'cache\jupyter\data'
$env:XDG_CACHE_HOME = Join-Path $ProjectRoot 'cache\xdg'
foreach ($CachePath in @($env:HF_HOME,$env:HF_HUB_CACHE,$env:HF_DATASETS_CACHE,$env:TORCH_HOME,$env:PIP_CACHE_DIR,$env:TEMP,$env:MPLCONFIGDIR,$env:IPYTHONDIR,$env:JUPYTER_CONFIG_DIR,$env:JUPYTER_RUNTIME_DIR,$env:JUPYTER_DATA_DIR,$env:XDG_CACHE_HOME)) {
    New-Item -ItemType Directory -Force -Path $CachePath | Out-Null
}
$NlpPython = Join-Path $ProjectRoot '.envs\run\Scripts\python.exe'
if (!(Test-Path $NlpPython)) { throw 'Run scripts/setup.ps1 first.' }
