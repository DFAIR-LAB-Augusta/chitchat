import gc
import os

from .config import FIG_DIR


def setup_environment() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
    os.environ['TF_FORCE_GPU_ALLOW_GROWTH'] = 'true'
    os.environ['TF_GPU_ALLOCATOR'] = 'cuda_malloc_async'
    gc.collect()
