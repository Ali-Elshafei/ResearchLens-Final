"""Project-local paths: keep downloads and caches under the project root."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
# Set before importing numerical libraries so new UI workers inherit the limit.
for variable in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
    os.environ[variable] = '4'
for name, relative in {
    'HF_HOME': 'cache/huggingface', 'HF_HUB_CACHE': 'cache/huggingface/hub',
    'HF_DATASETS_CACHE': 'cache/datasets', 'TORCH_HOME': 'cache/torch',
    'PIP_CACHE_DIR': 'cache/pip', 'TEMP': 'cache/tmp', 'TMP': 'cache/tmp',
    'MPLCONFIGDIR': 'cache/matplotlib', 'IPYTHONDIR': 'cache/ipython',
    'JUPYTER_CONFIG_DIR': 'cache/jupyter/config', 'JUPYTER_RUNTIME_DIR': 'cache/jupyter/runtime',
    'JUPYTER_DATA_DIR': 'cache/jupyter/data', 'XDG_CACHE_HOME': 'cache/xdg',
    'TORCHINDUCTOR_CACHE_DIR': 'cache/torchinductor',
}.items():
    path = ROOT / relative
    path.mkdir(parents=True, exist_ok=True)
    os.environ[name] = str(path)
os.environ['HF_HUB_DISABLE_SYMLINKS_WARNING'] = '1'
os.environ['HF_HUB_DISABLE_XET'] = '1'
DATA = ROOT / 'data'
MODELS = ROOT / 'models'
OUTPUTS = ROOT / 'outputs'
EMBEDDING_MODEL = 'sentence-transformers/all-MiniLM-L6-v2'
GENERATION_MODEL = 'Qwen/Qwen2.5-0.5B-Instruct'
SEED = 42

METHOD = 'hybrid'
TOP_K = 5
THRESHOLD = 0.25
RESULTS = OUTPUTS / 'revision'
