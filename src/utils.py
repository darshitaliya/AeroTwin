"""Shared helpers: paths, seeding, device selection, timing."""

import os
import random
import time
from pathlib import Path

import numpy as np
import torch

# Project root = folder that contains src/
ROOT = Path(__file__).resolve().parents[1]
DATA_RAW = ROOT / "data" / "raw"
DATA_PROCESSED = ROOT / "data" / "processed"
RESULTS = ROOT / "results"


def set_seed(seed: int = 42) -> None:
    """Make runs reproducible (same seed -> same results)."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)


def get_device() -> torch.device:
    """Use GPU if available (CUDA or Apple MPS), otherwise CPU."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def ensure_dir(path) -> Path:
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    return path


class Timer:
    """Usage: with Timer('training'): ..."""

    def __init__(self, name: str = "block"):
        self.name = name

    def __enter__(self):
        self.start = time.time()
        return self

    def __exit__(self, *exc):
        self.elapsed = time.time() - self.start
        print(f"[{self.name}] took {self.elapsed:.1f}s")
