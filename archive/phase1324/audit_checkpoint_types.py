"""Audit the local hash-checked checkpoints with NumPy float64 learning rates."""
import numpy as np
import torch

from audit import replay


if __name__ == "__main__":
    scalar_types = [np.core.multiarray.scalar, np.dtype, type(np.dtype(np.float64))]
    with torch.serialization.safe_globals(scalar_types):
        replay()

