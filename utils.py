import math
import random
import torch


def sample_sine_task(k_spt=10, k_qry=10, amplitude_range=(0.1, 5.0), phase_range=(0, math.pi), x_range=(-5.0, 5.0)):
    """Generate a single sine wave regression task.

    Returns:
      x_spt, y_spt, x_qry, y_qry as tensors of shape (k, 1)
    """
    A = random.uniform(*amplitude_range)
    phase = random.uniform(*phase_range)

    def sample_x(k):
        xs = [random.uniform(*x_range) for _ in range(k)]
        return torch.tensor(xs, dtype=torch.float32).unsqueeze(1)

    def f(x):
        return A * torch.sin(x + phase)

    x_spt = sample_x(k_spt)
    x_qry = sample_x(k_qry)
    y_spt = f(x_spt)
    y_qry = f(x_qry)

    return x_spt, y_spt, x_qry, y_qry
