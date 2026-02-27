import torch
import torch.nn as nn
from typing import Tuple

class SimpleIRMSelector(nn.Module):
    """
    Drop-in IRM placeholder:
    - scores each patch feature z_n with an MLP attention scorer
    - selects Top-M indices
    Replace with your real IRM module if needed.
    """
    def __init__(self, d: int, M: int):
        super().__init__()
        self.M = M
        self.scorer = nn.Sequential(
            nn.Linear(d, d // 2),
            nn.ReLU(inplace=True),
            nn.Linear(d // 2, 1)
        )

    def forward(self, Z: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Z: [N, d] patch features
        returns:
          Z_sel: [M, d]
          idx:   [M]
        """
        scores = self.scorer(Z).squeeze(-1)   # [N]
        M = min(self.M, Z.size(0))
        idx = torch.topk(scores, k=M, dim=0).indices
        Z_sel = Z[idx]
        return Z_sel, idx
