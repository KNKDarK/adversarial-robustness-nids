"""
Deterministic experiment seeding.

All randomness in the pipeline (train/validation split, weight initialisation,
DataLoader shuffling, attack random starts) must flow through `set_seed` so that
a run is reproducible from its seed alone.
"""

import os
import random

import numpy as np
import torch


def set_seed(seed: int = 42) -> int:
    """Seed Python, NumPy and PyTorch (CPU + CUDA) and make cuDNN deterministic."""
    seed = int(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    return seed


def torch_generator(seed: int = 42) -> torch.Generator:
    """Return a seeded torch.Generator for DataLoader shuffling."""
    generator = torch.Generator()
    generator.manual_seed(int(seed))
    return generator
