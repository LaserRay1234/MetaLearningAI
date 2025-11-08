import torch
import torch.nn as nn


class SmallMLP(nn.Module):
    """A small MLP suitable for 1D regression tasks (sine waves).

    Input: (batch, 1) -> Output: (batch, 1)
    """
    def __init__(self, hidden=40):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(1, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, 1),
        )

    def forward(self, x):
        return self.net(x)
